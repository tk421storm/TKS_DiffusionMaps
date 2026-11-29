using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using DiffusionMaps;

// Usage (--model <name> picks Models/<name>, default v6_mdm, as the mod):
//   LayoutCheck <mod root> [reference.txt]   deterministic sample vs the Python reference, plus timing
//   LayoutCheck <mod root> repair [n]        generate n layouts per seed setting, measures before and after repair
//   LayoutCheck <mod root> rock [n]          n layouts (2 mixed seeds) beside a wavy cliff: rock shell on and off (v1),
//                                            dig depth 0, 3 and 5 (models with a condition input)
//   LayoutCheck <mod root> program [n]       n layouts per colonist count with the room plan: completeness, attempts, types
//   LayoutCheck <mod root> furniture [name] [n]  n planned layouts, every room furnished by Models/<name> (default f1_mdm)
// Loads the native ONNX Runtime from <mod root>/Native/win-x64 the same way the mod does.
static class Program
{
    static int Main(string[] argv)
    {
        var list = argv.ToList();
        string modelName = "v6_mdm";
        int at = list.IndexOf("--model");
        if (at >= 0)
        {
            modelName = list[at + 1];
            list.RemoveRange(at, 2);
        }
        string[] args = list.ToArray();
        string root = args[0];
        string modelDir = Path.Combine(root, "Models", modelName);
        OnnxNative.EnsureLoaded(Path.Combine(root, "Native", "win-x64"));
        if (args.Length > 1 && args[1] == "blueprints")
            return Blueprints(Path.Combine(root, "data", "raw"), args.Length > 2 ? args[2] : null);
        Console.WriteLine($"native: {OnnxNative.LoadedPath}, ONNX Runtime {LayoutModel.RuntimeVersion}");
        using (var model = new LayoutModel(Path.Combine(modelDir, "model.onnx"), Path.Combine(modelDir, "model_meta.json")))
        {
            if (args.Length > 1 && args[1] == "rock")
                return RockFace(model, args.Length > 2 ? int.Parse(args[2]) : 8);
            if (args.Length > 1 && args[1] == "program")
                return Program_(model, args.Length > 2 ? int.Parse(args[2]) : 20);
            if (args.Length > 1 && args[1] == "repair")
                return Repair(model, args.Length > 2 ? int.Parse(args[2]) : 12);
            if (args.Length > 1 && args[1] == "furniture")
                return Furniture(model, Path.Combine(root, "Models", args.Length > 2 ? args[2] : "f1_mdm"),
                    args.Length > 3 ? int.Parse(args[3]) : 3);
            return Deterministic(model, args.Length > 1 ? args[1] : Path.Combine(modelDir, "ref_deterministic.txt"));
        }
    }

    /// <summary>BlueprintReader over every .bp in data/raw: headers, cells, things, truncated files; one file in detail if named.</summary>
    static int Blueprints(string dir, string detail)
    {
        var watch = Stopwatch.StartNew();
        int files = 0, noHeader = 0, truncated = 0;
        long cells = 0, things = 0, roofs = 0, floors = 0;
        foreach (string path in BlueprintReader.Files(dir))
        {
            BlueprintHeader h = null;
            int c = 0, t = 0, r = 0, f = 0, maxZ = -1;
            bool complete = BlueprintReader.Read(path, x => h = x, cell =>
            {
                c++; t += cell.things.Count; r += cell.roof ? 1 : 0; f += cell.terrain != null ? 1 : 0; maxZ = Math.Max(maxZ, cell.z);
            });
            files++;
            if (h == null) { noHeader++; continue; }
            if (!complete) truncated++;
            cells += c; things += t; roofs += r; floors += f;
            if (detail != null && h.name == detail)
                Console.WriteLine($"{h.name}: seed {h.seed} coverage {h.coverage} tile {h.tile} biome {h.biome} rect ({h.x},{h.z}) {h.width}x{h.height} " +
                    $"map {h.mapSize} year {h.inGameYear} version {h.version}; {c} cells, {t} things, {r} roofed, {f} floors, max z {maxZ}, complete {complete}");
        }
        Console.WriteLine($"{files} files in {watch.Elapsed.TotalSeconds:F0} s: {noHeader} without header, {truncated} truncated; " +
            $"{cells} cells, {things} things, {roofs} roofed, {floors} floors");
        return noHeader == 0 ? 0 : 1;
    }

    /// <summary>
    /// n layouts with the room plan (6 colonists), then the furniture model on every enclosed room the way the mod calls
    /// it (FurnitureModel.Window, Sample, Pieces): timing, pieces per room type, and the first rooms as ASCII.
    /// </summary>
    static int Furniture(LayoutModel layoutModel, string dir, int n)
    {
        using (var fm = new FurnitureModel(dir))
        {
            var cats = new Categories(layoutModel.meta);
            var rng = new Random(7);
            int rooms = 0, pieces = 0, shown = 0, tooBig = 0;
            long ms = 0;
            var byType = new Dictionary<string, (int rooms, int pieces)>();
            var byClass = new Dictionary<string, int>();
            for (int k = 0; k < n; k++)
            {
                GeneratedLayout layout = LayoutGenerator.Generate(layoutModel, cats, new GenerateOptions { colonists = 6, density = 4 }, rng);
                int w = layout.size;
                int[] grid = layout.grid;
                LayoutGrid.Regions regions = LayoutGrid.Rooms(grid, w, cats);
                var cellsByRoom = new Dictionary<int, List<int>>();
                for (int i = 0; i < grid.Length; i++)
                    if (regions.Enclosed(i) && regions.area[regions.label[i]] <= RoomPlanner.MaxRoom && cats.RoomType(grid[i]))
                    {
                        if (!cellsByRoom.TryGetValue(regions.label[i], out List<int> list))
                            cellsByRoom[regions.label[i]] = list = new List<int>();
                        list.Add(i);
                    }
                foreach (var pair in cellsByRoom.OrderBy(p => p.Key))
                {
                    string type = layout.plan?.ForRegion(pair.Key)?.type
                        ?? cats.Name(pair.Value.GroupBy(i => grid[i]).OrderByDescending(g => g.Count()).First().Key);
                    int[] cond = fm.Window(w, pair.Value, i => cats.Blocking(grid[i]), i => grid[i] == cats.door,
                        i => regions.label[i] == pair.Key, 30, out int x0, out int z0);
                    if (cond == null)
                    {
                        tooBig++;
                        continue;
                    }
                    var watch = Stopwatch.StartNew();
                    List<FurnitureModel.Piece> ps = fm.Sample(rng, cond, fm.RoomTypeIndex(type), out int[] tokens);
                    ms += watch.ElapsedMilliseconds;
                    rooms++;
                    pieces += ps.Count;
                    byType.TryGetValue(type, out var t);
                    byType[type] = (t.rooms + 1, t.pieces + ps.Count);
                    foreach (FurnitureModel.Piece p in ps)
                        byClass[p.ClassName] = byClass.TryGetValue(p.ClassName, out int c) ? c + 1 : 1;
                    if (shown++ < 8)
                        Console.WriteLine($"{type} ({pair.Value.Count} cells, type input {fm.RoomTypeIndex(type)}): " +
                            string.Join(", ", ps.Select(p => $"{p.ClassName}@{"NESW"[p.rot]} {p.cells.Count}")) + "\n" + fm.Render(tokens, cond));
                }
            }
            Console.WriteLine($"{rooms} rooms ({tooBig} too large) in {n} layouts, {pieces} pieces, {(rooms > 0 ? ms / rooms : 0)} ms per room");
            foreach (var t in byType.OrderBy(p => p.Key))
                Console.WriteLine($"  {t.Key,-14} {t.Value.rooms,3} rooms, {(double)t.Value.pieces / t.Value.rooms:F1} pieces per room");
            Console.WriteLine("  classes: " + string.Join(", ", byClass.OrderByDescending(p => p.Value).Select(p => $"{p.Key} {p.Value}")));
            return rooms > 0 ? 0 : 1;
        }
    }

    static int Deterministic(LayoutModel model, string reference)
    {
        int n = model.Size;
        int[] grid = model.Sample(null, deterministic: true, cond: model.HasCondition ? LayoutModel.ReferenceScene(n) : null,
            density: model.HasDensity ? LayoutModel.ReferenceDensity : (int?)null,
            edgeLabels: model.HasEdge ? LayoutModel.ReferenceEdge() : null,
            quality: model.HasQuality ? LayoutModel.ReferenceQuality : (int?)null);
        string[] want = File.ReadAllLines(reference).Where(l => l.Length > 0).ToArray();
        int same = 0;
        for (int z = 0; z < n; z++)
        {
            // base 36, or decimal ids separated by spaces for models with more categories (furniture)
            int[] row = want[z].Contains(' ') ? want[z].Split(' ').Select(int.Parse).ToArray()
                : want[z].Select(c => LayoutModel.Base36.IndexOf(c)).ToArray();
            for (int x = 0; x < n; x++)
                if (row[x] == grid[z * n + x])
                    same++;
        }
        Console.WriteLine($"deterministic sample vs reference: {same}/{n * n} cells identical ({100.0 * same / (n * n):F2}%)");

        var watch = Stopwatch.StartNew();
        const int runs = 5;
        for (int i = 0; i < runs; i++)
            model.Sample(new Random(i));
        Console.WriteLine($"stochastic sampling, all threads: {watch.ElapsedMilliseconds / runs} ms per layout");
        return same == n * n ? 0 : 1;
    }

    /// <summary>Averages of the layout measures before and after repair, per seed setting; prints the first layout of each.</summary>
    static int Repair(LayoutModel model, int count)
    {
        var cats = new Categories(model.meta);
        var settings = new List<GenerateOptions>
        {
            new GenerateOptions { seeds = 0 },
            new GenerateOptions { seeds = 2, shape = SeedShape.Corner },
            new GenerateOptions { seeds = 2, shape = SeedShape.Diagonal },
            new GenerateOptions { seeds = 1, shape = SeedShape.Staircase },
            new GenerateOptions { seeds = 2, shape = SeedShape.Mixed },
        };
        if (model.HasDensity)
            for (int d = 0; d < model.meta.densityBuckets; d++)
                settings.Add(new GenerateOptions { seeds = 0, density = d });
        int problems = 0;
        foreach (GenerateOptions options in settings)
        {
            var rng = new Random(11);
            double[] before = new double[6], after = new double[6];
            var total = new RepairReport();
            long ms = 0;
            for (int i = 0; i < count; i++)
            {
                GeneratedLayout layout = LayoutGenerator.Generate(model, cats, options, rng);
                Add(before, layout.before);
                Add(after, layout.after);
                ms += layout.sampleMs;
                RepairReport r = layout.repairs;
                total.diagonalFills += r.diagonalFills; total.straysRemoved += r.straysRemoved;
                total.gapDoors += r.gapDoors; total.pocketsFilled += r.pocketsFilled; total.addedDoors += r.addedDoors;
                total.leaksClosed += r.leaksClosed; total.looseToCover += r.looseToCover; total.misplacedDoors += r.misplacedDoors; total.doorsMerged += r.doorsMerged;
                total.unresolvedRooms += r.unresolvedRooms;
                problems += layout.after.diagonalJoints + layout.after.strayWalls;
                if (i == 0)
                    Console.WriteLine($"\n== {options}: first layout, before | after repair\n" +
                        LayoutGrid.RenderSideBySide(new[] { layout.raw, layout.grid }, layout.size, cats));
            }
            Console.WriteLine($"== {options}: {count} layouts, {ms / count} ms sampling each");
            Console.WriteLine("            wall-like  floor  rooms  with door  unreachable  diag joints  stray walls");
            Console.WriteLine($"  before  {Row(before, count)}");
            Console.WriteLine($"  after   {Row(after, count)}");
            Console.WriteLine($"  repairs (totals): {total}");
        }
        return problems == 0 ? 0 : 1;
    }

    /// <summary>
    /// A cliff on the east side of the window with a wavy face; rock must survive repair except for mined doors and, with a
    /// dig depth, cells the model built on.
    /// </summary>
    static int RockFace(LayoutModel model, int count)
    {
        var cats = new Categories(model.meta);
        int w = model.Size;
        int rockLost = 0, unreachable = 0;
        int problems = 0;
        var settings = model.HasCondition
            ? new[] { (false, 0), (false, 3), (false, 5) }
            : new[] { (false, 0), (true, 0) };
        foreach ((bool shell, int dig) in settings)
        {
            string label = model.HasCondition ? $"dig depth {dig}" : $"rock shell {(shell ? "on" : "off")}";
            var rng = new Random(5);
            double rooms = 0, rockRooms = 0, built = 0;
            int rockDoors = 0, seedsPlaced = 0, dug = 0;
            for (int i = 0; i < count; i++)
            {
                double phase = rng.NextDouble() * 6;
                var rock = new bool[w * w];
                for (int z = 0; z < w; z++)
                    for (int x = 0; x < w; x++)
                        rock[z * w + x] = x > 32 + 4 * Math.Sin(z / 4.0 + phase);
                var options = new GenerateOptions { seeds = 2, shape = SeedShape.Mixed, rockShell = shell, digDepth = dig };
                GeneratedLayout layout = LayoutGenerator.Generate(model, cats, options, rng, rock: rock);
                rooms += layout.after.rooms;
                built += layout.after.wallLike;
                rockDoors += layout.repairs.rockDoors;
                seedsPlaced += layout.seedsPlaced;
                dug += layout.dug;
                // rooms with rock in their outline
                var regions = LayoutGrid.Label(layout.grid, layout.size, v => !cats.WallLike(v));
                var touching = new System.Collections.Generic.HashSet<int>();
                for (int c = 0; c < layout.grid.Length; c++)
                    if (layout.grid[c] == Categories.Rock)
                        foreach (int nb in LayoutGrid.Neighbours4(c, layout.size))
                            if (regions.Enclosed(nb))
                                touching.Add(regions.label[nb]);
                rockRooms += touching.Count;
                // every rock cell of the window must still be rock, or a door mined through it, or (dig depth) built on
                // within reach of the face
                for (int z = 0; z < layout.size; z++)
                    for (int x = 0; x < layout.size; x++)
                    {
                        int wi = z * w + x;
                        int v = layout.grid[z * layout.size + x];
                        if (rock[wi] && v != Categories.Rock && v != cats.door && layout.raw[wi] == Categories.Rock)
                        {
                            problems++;
                            rockLost++;
                        }
                    }
                problems += layout.after.inaccessibleRooms;
                unreachable += layout.after.inaccessibleRooms;
                if (i == 0)
                    Console.WriteLine($"\n== {label}: first layout, before | after repair\n" +
                        LayoutGrid.RenderSideBySide(new[] { layout.raw, layout.grid }, layout.size, cats));
            }
            Console.WriteLine($"== {label}: {count} layouts: {built / count:F0} built wall-like cells, " +
                $"{rooms / count:F1} rooms, {rockRooms / count:F1} rooms using rock, {rockDoors} doors mined through rock, " +
                $"{dug / (double)count:F1} rock cells dug, {seedsPlaced} seeds placed");
        }
        Console.WriteLine(problems == 0 ? "rock check: ok"
            : $"rock check: {problems} problems ({rockLost} rock cells overwritten, {unreachable} rooms unreachable)");
        return problems == 0 ? 0 : 1;
    }

    /// <summary>
    /// The room plan at the mod's defaults (no seeds, density 4) for 3, 6 and 10 colonists: how often the whole program fits,
    /// attempts needed, what is missing, and the room types; prints the first layout before and after planning.
    /// </summary>
    static int Program_(LayoutModel model, int count)
    {
        var cats = new Categories(model.meta);
        int incomplete = 0;
        foreach (int colonists in new[] { 3, 6, 10 })
        {
            var rng = new Random(23);
            var options = new GenerateOptions { density = model.HasDensity ? 4 : (int?)null, colonists = colonists };
            int complete = 0, attempts = 0, relabelled = 0, rooms = 0;
            var missing = new Dictionary<string, int>();
            var types = new Dictionary<string, int>();
            for (int i = 0; i < count; i++)
            {
                GeneratedLayout layout = LayoutGenerator.Generate(model, cats, options, rng);
                RoomPlan plan = layout.plan;
                if (plan == null)
                {
                    Console.WriteLine("model has no room types: no plan");
                    return 1;
                }
                if (plan.Complete) complete++;
                attempts += plan.attempts;
                relabelled += plan.Relabelled;
                rooms += plan.rooms.Count;
                foreach (string m in plan.missing)
                {
                    string key = m.StartsWith("beds") ? "beds" : m;
                    missing[key] = missing.TryGetValue(key, out int c) ? c + 1 : 1;
                }
                foreach (PlannedRoom r in plan.rooms)
                    types[r.type] = types.TryGetValue(r.type, out int c) ? c + 1 : 1;
                if (i == 0)
                {
                    Console.WriteLine($"\n== {colonists} colonists: first layout, model types | planned\n  {plan}");
                    int[] modelTypes = (int[])layout.grid.Clone();
                    var regions = LayoutGrid.Rooms(layout.grid, layout.size, cats);
                    foreach (PlannedRoom r in plan.rooms)
                        if (r.modelType != null && r.type != r.modelType)
                            for (int c = 0; c < modelTypes.Length; c++)
                                if (regions.label[c] == r.region && cats.RoomType(modelTypes[c]))
                                    modelTypes[c] = cats.Id(r.modelType);
                    Console.WriteLine(LayoutGrid.RenderSideBySide(new[] { modelTypes, layout.grid }, layout.size, cats));
                }
            }
            incomplete += count - complete;
            Console.WriteLine($"== {colonists} colonists, {count} layouts: complete {complete}/{count}, {attempts / (double)count:F1} attempts each, " +
                $"{rooms / (double)count:F1} typed rooms, {relabelled / (double)count:F1} relabelled");
            Console.WriteLine("  missing: " + (missing.Count == 0 ? "none" : string.Join(", ", missing.OrderBy(p => p.Key).Select(p => $"{p.Key} {p.Value}"))));
            Console.WriteLine("  types:   " + string.Join(", ", types.OrderByDescending(p => p.Value).Select(p => $"{p.Key} {p.Value}")));
        }
        return incomplete == 0 ? 0 : 1;
    }

    static void Add(double[] sum, LayoutStats s)
    {
        sum[0] += s.wallLike; sum[1] += s.floor; sum[2] += s.rooms; sum[3] += s.roomsWithDoor;
        sum[4] += s.inaccessibleRooms; sum[5] += s.diagonalJoints;
    }

    static string Row(double[] sum, int n) =>
        $"{sum[0] / n,9:F1}  {sum[1] / n,5:F0}  {sum[2] / n,5:F1}  {sum[3] / n,9:F1}  {sum[4] / n,11:F1}  {sum[5] / n,11:F1}";
}
