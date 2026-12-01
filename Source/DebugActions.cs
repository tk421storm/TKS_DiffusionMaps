using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using LudeonTK;
using RimWorld;
using RimWorld.BaseGen;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// Dev-mode actions for checking the model inside the game. They work from the main menu as well as in a game
    /// (allowedGameStates = Invalid means no restriction).
    /// </summary>
    public static class DebugActions
    {
        const string Category = "DiffusionMaps";

        [DebugAction(Category, "Sample layout (log)", allowedGameStates = AllowedGameStates.Invalid)]
        static void SampleLayout()
        {
            Run("Sample layout", () =>
            {
                var report = new StringBuilder();
                var watch = Stopwatch.StartNew();
                LayoutModel m = DiffusionMapsMod.Model;
                report.AppendLine($"model ready in {watch.ElapsedMilliseconds} ms (ONNX Runtime {LayoutModel.RuntimeVersion}, native {OnnxNative.LoadedPath})");
                int seed = Rand.Int;
                watch.Restart();
                int[] grid = m.Sample(new Random(seed));
                report.AppendLine($"sampled 1 layout in {watch.ElapsedMilliseconds} ms ({m.meta.sampler.steps} steps, seed {seed}, " +
                    $"condition input {(m.HasCondition ? "yes" : "no")}, density input {(m.HasDensity ? "yes" : "no")})");
                report.Append(Render(grid, m.meta));
                Log.Message(report.ToString());
            });
        }

        [DebugAction(Category, "Benchmark (all threads vs 1 thread)", allowedGameStates = AllowedGameStates.Invalid)]
        static void Benchmark()
        {
            Run("Benchmark", () =>
            {
                var report = new StringBuilder();
                Time(report, "all threads", DiffusionMapsMod.Model);
                using (LayoutModel single = DiffusionMapsMod.Instance.LoadModel(threads: 1))
                    Time(report, "1 thread", single);
                Log.Message(report.ToString());
            });
        }

        /// <summary>
        /// Deterministic sample (argmax, no noise), written as base-36 digits to runs/ingame_deterministic.txt so it can be
        /// compared with the Python reference sampler (train/ort_reference.py). Models with a condition or density input
        /// get the reference scene (LayoutModel.ReferenceScene).
        /// </summary>
        [DebugAction(Category, "Deterministic sample (write file)", allowedGameStates = AllowedGameStates.Invalid)]
        static void DeterministicSample()
        {
            Run("Deterministic sample", () =>
            {
                LayoutModel m = DiffusionMapsMod.Model;
                int[] grid = m.Sample(null, deterministic: true, cond: m.HasCondition ? LayoutModel.ReferenceScene(m.Size) : null,
                    density: m.HasDensity ? LayoutModel.ReferenceDensity : (int?)null,
                    edgeLabels: m.HasEdge ? LayoutModel.ReferenceEdge() : null,
                    quality: m.HasQuality ? LayoutModel.ReferenceQuality : (int?)null,
                    rooms: m.HasRooms ? m.ReferenceRooms() : null, digBias: m.Dig ? LayoutModel.ReferenceDigBias : 0f);
                string dir = Path.Combine(DiffusionMapsMod.Instance.Content.RootDir, "runs");
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, "ingame_deterministic.txt");
                File.WriteAllText(path, Digits(grid, m.Size));
                Log.Message($"[DiffusionMaps] wrote {path}\n{Render(grid, m.meta)}");
            });
        }

        /// <summary>Vanilla's side: its SettlementSizeRange midpoint (34-38). Ours is the model's whole window (64 for v4, v5).</summary>
        const int VanillaSize = 36;
        /// <summary>Space between the two sides, and between the squares of a quality sweep (room for the edge display's
        /// rings, EdgeDisplay.Distance outside each square).</summary>
        const int CompareGap = 12;

        /// <summary>
        /// Opens the options window (Dialog_GenerateBase): faction, room plan and the model's inputs (quality, edges,
        /// density, whole base, dig depth), then "Place" makes a map tool. Each click builds a base (or a 2x2 quality sweep,
        /// or a vanilla comparison) with the options as they were set; right-click stops.
        /// </summary>
        /// <summary>Logs what the room rules ask for, per faction, on the tile of one of its settlements.</summary>
        [DebugAction(Category, "Settlement brief (log)...", allowedGameStates = AllowedGameStates.PlayingOnMap)]
        static void LogSettlementBrief()
        {
            var options = new List<FloatMenuOption>
            {
                new FloatMenuOption("every faction", () => LogBriefs(GenerateChoices.Factions().ToList())),
            };
            options.AddRange(GenerateChoices.Factions().Select(f =>
                new FloatMenuOption($"{f.Name} ({f.def.label})", () => LogBriefs(new List<Faction> { f }))));
            Find.WindowStack.Add(new FloatMenu(options));
        }

        static void LogBriefs(List<Faction> factions) => Run("Settlement brief", () =>
        {
            foreach (Faction f in factions)
            {
                var settlement = Find.WorldObjects.Settlements.Where(s => s.Faction == f).RandomElementWithFallback();
                SettlementBrief brief = SettlementBrief.For(f, settlement?.Tile ?? Find.CurrentMap.Tile, Rand.Int);
                var cats = new Categories(DiffusionMapsMod.Model.meta);
                string unknown = string.Join(", ", brief.rooms.Select(r => r.category).Distinct().Where(c => cats.Id(c) < 0));
                Log.Message($"[DiffusionMaps] settlement brief, {(settlement == null ? "current tile" : "tile of " + settlement.Label)}: {brief}" +
                    (unknown.Length > 0 ? $"  WARNING: room types the model doesn't have: {unknown}\n" : ""));
            }
        });

        [DebugAction(Category, "Generate base...", allowedGameStates = AllowedGameStates.PlayingOnMap)]
        static void GenerateBase() => Find.WindowStack.Add(new Dialog_GenerateBase());

        /// <summary>Real time when the last layout was finished: a click within a second after (a double click) is ignored.</summary>
        static float lastBuilt = -10f;

        /// <summary>One base to build: where, and the options for it.</summary>
        class Job
        {
            public CellRect rect;
            public GenerateOptions options;
            public string label;
        }

        public static void OnClick(IntVec3 click, GenerateChoices choices)
        {
            if (UnityEngine.Time.realtimeSinceStartup - lastBuilt < 1f)
                return;
            Run("Generate base", () =>
            {
                Map map = Find.CurrentMap;
                Faction faction = choices.faction;
                if (faction == null)
                {
                    Messages.Message("Pick a faction first.", MessageTypeDefOf.RejectInput, false);
                    return;
                }
                // Buildings spawned by the last click and destroyed by this one before the map's next update would leave
                // their power connections queued for things that no longer exist (crash in PowerConnectionMaker): settle
                // the power grid first, and again after building.
                map.powerNetManager.UpdatePowerNetsAndConnections_First();
                LayoutModel model = DiffusionMapsMod.Model;
                int size = model.Size;
                bool sweep = choices.sweep && model.HasQuality;
                bool compare = choices.compare && !sweep;
                var jobs = new List<Job>();
                if (sweep)
                {
                    // best top left, then reading order: 3 2 / 1 0
                    int half = CompareGap / 2;
                    for (int k = 0; k < 4; k++)
                    {
                        int x0 = k % 2 == 0 ? click.x - half - size : click.x + half;
                        int z0 = k < 2 ? click.z + half : click.z - half - size;
                        GenerateOptions o = choices.Options();
                        o.quality = Math.Max(0, model.meta.qualityBuckets - 1 - k);
                        jobs.Add(new Job { rect = new CellRect(x0, z0, size, size), options = o, label = $"quality {o.quality}" });
                    }
                }
                else
                {
                    CellRect ours = compare
                        ? new CellRect(click.x + CompareGap / 2, click.z - size / 2, size, size)
                        : new CellRect(click.x - size / 2, click.z - size / 2, size, size);
                    jobs.Add(new Job { rect = ours, options = choices.Options(), label = "diffusion" });
                }
                var vanilla = new CellRect(click.x - CompareGap / 2 - VanillaSize, click.z - VanillaSize / 2, VanillaSize, VanillaSize);
                CellRect inside = CellRect.WholeMap(map).ContractedBy(1);
                if (jobs.Any(j => !j.rect.FullyContainedWithin(inside)) || (compare && !vanilla.FullyContainedWithin(inside)))
                {
                    string need = sweep ? $"{2 * size + CompareGap}x{2 * size + CompareGap}" : compare ? $"{VanillaSize + CompareGap + size}x{size}" : $"{size}x{size}";
                    Messages.Message($"Not enough room here: needs {need} cells inside the map.", MessageTypeDefOf.RejectInput, false);
                    return;
                }

                // every square's edges are read before anything is built, so one square doesn't count another as base
                var readings = new EdgeLabels.Reading[jobs.Count];
                if (model.HasEdge)
                    for (int k = 0; k < jobs.Count; k++)
                        jobs[k].options.edgeLabels = LayoutPlacer.EdgeFor(map, jobs[k].rect, size, jobs[k].options.edge, out readings[k]);

                var cats = new Categories(model.meta);
                SettlementBrief brief = null;
                if (choices.plan == GenerateChoices.BriefPlan)
                {
                    brief = SettlementBrief.For(faction, map.Tile, Rand.Int);
                    foreach (Job job in jobs)
                        job.options.program = brief.Program();
                }
                var report = new StringBuilder();
                report.AppendLine($"[DiffusionMaps] {faction.Name} ({faction.def.label}), model {DiffusionMapsMod.ModelName}, {jobs[0].options}" +
                    (sweep ? ", quality sweep 3 2 / 1 0" : ""));
                if (brief != null)
                    report.Append("brief: ").Append(brief);
                int[] vanillaGrid = null;
                if (compare)
                {
                    var watch = Stopwatch.StartNew();
                    LayoutPlacer.ClearRect(map, vanilla);
                    GenerateVanilla(map, vanilla, faction);
                    vanillaGrid = LayoutPlacer.ReadBack(map, vanilla, cats);
                    report.AppendLine($"vanilla  {vanilla} in {watch.ElapsedMilliseconds} ms: {LayoutStats.Of(vanillaGrid, VanillaSize, cats)}");
                    MoteMaker.ThrowText(Label(vanilla), map, "vanilla", 8f);
                }

                int seed = Rand.Int;   // the same for every square of a sweep
                bool display = DiffusionMapsMod.Settings.displayEdges && model.HasEdge;
                for (int k = 0; k < jobs.Count; k++)
                {
                    Job job = jobs[k];
                    GenerateOptions options = job.options;
                    LayoutPlacer.Result result = LayoutPlacer.Generate(map, job.rect, faction, model, options, seed);
                    GeneratedLayout layout = result.layout;
                    if (jobs.Count > 1)
                        report.AppendLine($"== {job.label}");
                    string rockMode = model.Dig ? $"dig bias {options.digBias:0.00}, {layout.dug} rock and water cells built into"
                        : model.HasCondition ? $"dig depth {options.digDepth}, {layout.dug} rock cells dug" : $"rock shell {(options.rockShell ? "on" : "off")}";
                    report.AppendLine($"ours     {result.rect} sampled in {layout.sampleMs} ms, seed {seed}, {layout.seedsPlaced} seeds placed, {rockMode}, {result.rock} rock, {result.water} bridgeable water and {result.obstacles} other obstacle cells");
                    if (model.HasEdge)
                        report.AppendLine("  edges:  " + (options.edgeLabels == null ? "none"
                            : readings[k] != null ? readings[k].ToString()
                            : options.edge.ToString()));
                    if (model.HasRooms)
                        report.AppendLine("  rooms input: " + (layout.roomCounts == null ? "unknown"
                            : string.Join(", ", model.meta.roomsInput.Select((t, i) => (t, n: layout.roomCounts[i])).Where(p => p.n > 0).Select(p => $"{p.n} {p.t}"))));
                    report.AppendLine($"  model:  {layout.before}");
                    report.AppendLine(options.raw ? "  repair: skipped (raw model output)" : $"  repair: {layout.repairs}");
                    if (options.pathFloors && !options.raw)
                        report.AppendLine($"  floors: {layout.floorDropped} model floor cells outside rooms dropped, {layout.floorPaved} path cells paved");
                    report.AppendLine($"  built:  {layout.after}");
                    report.AppendLine("  placed: " + string.Join(", ", result.placed.Select(p => $"{p.Key} {p.Value}")));
                    if (layout.plan != null)
                        report.AppendLine("  program: " + layout.plan);
                    if (result.furnitureModel != null)
                        report.AppendLine($"  furniture model: {result.furnitureRooms} rooms sampled in {result.furnitureMs} ms");
                    else if (options.furnitureModel && !options.raw)
                        report.AppendLine("  furniture model: not installed (rules only)");
                    report.AppendLine("  room roles: " + RoomFurnisher.RoleReport(map, result));
                    foreach (string room in result.furnitureSamples)
                        report.AppendLine("  model room " + room);
                    // the two sides differ in size, so one after the other
                    if (compare)
                        report.AppendLine("vanilla:").Append(LayoutGrid.Render(vanillaGrid, VanillaSize, cats)).AppendLine("ours:");
                    report.Append(LayoutGrid.Render(layout.grid, layout.size, cats));
                    if (display)
                        EdgeDisplay.Draw(map, result.rect, size, options.edgeLabels);
                    MoteMaker.ThrowText(Label(result.rect), map, job.label, 8f);
                }
                if (display)
                    report.AppendLine("edge display: " + EdgeDisplay.Legend());
                map.powerNetManager.UpdatePowerNetsAndConnections_First();
                Log.Message(report.ToString());
            });
            lastBuilt = UnityEngine.Time.realtimeSinceStartup;
        }

        static UnityEngine.Vector3 Label(CellRect rect) => new IntVec3(rect.CenterCell.x, 0, rect.maxZ + 2).ToVector3Shifted();

        /// <summary>The same call GenStep_Settlement makes, without pawns.</summary>
        static void GenerateVanilla(Map map, CellRect rect, Faction faction)
        {
            var parms = new ResolveParams
            {
                rect = rect,
                faction = faction,
                settlementDontGeneratePawns = true,
            };
            BaseGen.globalSettings.map = map;
            BaseGen.globalSettings.minBuildings = 1;
            BaseGen.globalSettings.minBarracks = 1;
            if (faction == Faction.OfEmpire)
            {
                BaseGen.globalSettings.minThroneRooms = 1;
                BaseGen.globalSettings.minLandingPads = 1;
            }
            BaseGen.symbolStack.Push("settlement", parms);
            BaseGen.Generate();
        }

        static void Time(StringBuilder report, string label, LayoutModel m)
        {
            var watch = Stopwatch.StartNew();
            m.Sample(new Random(1));   // warm-up
            long first = watch.ElapsedMilliseconds;
            const int runs = 3;
            watch.Restart();
            for (int i = 0; i < runs; i++)
                m.Sample(new Random(i + 2));
            report.AppendLine($"{label}: first sample {first} ms, then {watch.ElapsedMilliseconds / runs} ms per sample ({m.meta.sampler.steps} steps)");
        }

        static void Run(string name, Action action)
        {
            try
            {
                action();
            }
            catch (Exception e)
            {
                Log.Error($"[DiffusionMaps] {name} failed: {e}");
            }
        }

        /// <summary>ASCII picture, north at the top, with the model's category characters.</summary>
        public static string Render(int[] grid, ModelMeta meta) => LayoutGrid.Render(grid, meta.window, new Categories(meta));

        /// <summary>One line per row, row 0 (south) first, one base-36 digit per cell (as train/ort_reference.py).</summary>
        public static string Digits(int[] grid, int n)
        {
            var sb = new StringBuilder();
            for (int z = 0; z < n; z++)
            {
                for (int x = 0; x < n; x++)
                    sb.Append(LayoutModel.Base36[grid[z * n + x]]);
                sb.Append('\n');
            }
            return sb.ToString();
        }
    }
}
