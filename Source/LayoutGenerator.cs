using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace DiffusionMaps
{
    public enum SeedShape
    {
        /// <summary>L-shaped corner, arms of 3-5 cells.</summary>
        Corner,
        /// <summary>Two walls touching corner to corner; the model tends to finish them as cut room corners.</summary>
        Diagonal,
        /// <summary>A 4-connected diagonal staircase of 5-7 cells; gives curved walls.</summary>
        Staircase,
        /// <summary>Corner and diagonal seeds alternating.</summary>
        Mixed,
    }

    /// <summary>What the edge input (v5 models) is given.</summary>
    public enum EdgeMode
    {
        /// <summary>Read from the map around the square (EdgeLabels.FromMap): rock beyond = blocked, buildings = base,
        /// else exposed.</summary>
        Terrain,
        AllExposed,
        AllUnknown,
        AllBlocked,
        /// <summary>No edge information (all 0, as edge_drop in training).</summary>
        None,
    }

    public class GenerateOptions
    {
        public int seeds;
        public SeedShape shape = SeedShape.Corner;
        /// <summary>
        /// The model has no idea where water is, so on dry ground its bridges are blobs of noise. When false, bridges are
        /// ruled out during sampling and the model picks floor or empty instead.
        /// </summary>
        public bool allowBridges;
        /// <summary>
        /// Give natural rock to the model as a "shell": its outermost cells as wall, the inside as empty. The model then
        /// treats a mountain like a long building wall and builds rooms against it. With false, rock is plain empty,
        /// which the model reads as open ground and keeps away from (docs/HISTORY.md, step A).
        /// Only for models without a condition input (v1, v2a).
        /// </summary>
        public bool rockShell = true;
        /// <summary>
        /// Models with a condition input: rock cells this close to open ground (4-steps) are left free for the model; where
        /// it builds there the rock is mined, the rest stays rock. 0 = rock is fixed as is. 3 matches how real bases hug
        /// and dig into rock (docs/HISTORY.md, v2 evaluation). Not used by dig models (v8), which take digBias instead.
        /// </summary>
        public int digDepth = 3;
        /// <summary>
        /// Dig models (v8): all rock and water is the model's to build into; this is added to its "empty" logit there.
        /// Above 0 the base hugs the mountain and keeps to dry land, below 0 it carves into rock and bridges water.
        /// </summary>
        public float digBias = DefaultDigBias;
        /// <summary>v8, train/dig_sweep.py (docs/history/v8_mdm/2026-12-01_dig_bias): at 0.5 the model builds on 26% of the
        /// rock and water of verified maps (real bases 25%) and bridges 13% of water (real 9%); 0 digs 36%, 1.0 18%.</summary>
        public const float DefaultDigBias = 0.5f;
        /// <summary>Models with the rooms input (v7+): with a program, its rooms per type go to the model (types it doesn't
        /// ask for as 0); without one they are unknown.</summary>
        public bool roomsInput = true;
        /// <summary>Models with a density input: structure-share bucket 0 (sparse) to K-1 (dense); null = unknown.</summary>
        public int? density;
        /// <summary>Colonists to plan the base for (RoomPlanner); null = keep the model's room types.</summary>
        public int? colonists;
        /// <summary>The rooms the base must have (SettlementBrief.Program); takes the place of colonists.</summary>
        public List<ProgramRoom> program;
        /// <summary>With colonists or a program: layouts sampled until one takes all of it; the most complete is kept.</summary>
        public int planAttempts = 4;
        /// <summary>Floor outside rooms from the buildings (FloorPlanner: paths between outside doors) instead of the model.</summary>
        public bool pathFloors = true;
        /// <summary>
        /// Sampling steps. 32, not the 16 the model was exported with: with 16, neighbouring cells decided in the same step
        /// draw a wall line twice in places (34 cells of short doubled patches per base against 15 at 32, real 12;
        /// train/wall_room_stats.py).
        /// </summary>
        public int steps = 32;
        /// <summary>
        /// Cover, traps and turrets. Off for now (user, 2026-11-29: security is a final step of its own): they are ruled
        /// out while sampling, and the cover repair makes of loose walls is removed. Embrasures stay (placed as walls).
        /// </summary>
        public bool defense;
        /// <summary>
        /// The model's output as sampled, for looking at the model itself: no repair, floor step, room plan or furniture.
        /// Sampling is unchanged (rock and obstacle conditions, logit adjustment, no bridges).
        /// </summary>
        public bool raw;
        /// <summary>Furnish rooms with the furniture model (v5) before the rules, when it is installed (Models/f1_mdm).</summary>
        public bool furnitureModel = true;
        /// <summary>Models with a quality input: bucket 0 (worst) to K-1 (best); null = unknown.</summary>
        public int? quality;
        /// <summary>Models with the whole-base input: 1 whole base, 0 slice of a bigger base, 2 unknown.</summary>
        public int whole = 1;
        /// <summary>Models with an edge input: where its labels come from.</summary>
        public EdgeMode edge = EdgeMode.Terrain;
        /// <summary>The 16 edge labels given to the model (side * 4 + quarter), set by the placer from edge; null = none.</summary>
        public int[] edgeLabels;
        /// <summary>Added to the door logit: training's class weights raise rare classes (doors: 12.5x in v5, offset -1.5; 3x in v6,
        /// offset -0.25); train/door_sweep.py measures the offset per model.</summary>
        public float doorBias = DefaultDoorBias;
        public const float DefaultDoorBias = -0.25f;

        public override string ToString() =>
            (seeds == 0 ? "no seeds" : $"{seeds} {shape} seed{(seeds > 1 ? "s" : "")}") + (density.HasValue ? $", density {density}" : "") +
            $", quality {(quality.HasValue ? quality.ToString() : "unknown")}, whole {whole}, edges {edge}, door bias {doorBias:0.00}, " +
            $"dig bias {digBias:0.0}, {steps} steps" +
            (colonists.HasValue && !raw ? $", program for {colonists} colonists" : "") + (raw ? ", raw model output" : "");
    }

    public class GeneratedLayout
    {
        /// <summary>The model's window side: layouts are the whole window (48x48 for v3), never a crop of it.</summary>
        public int size;
        /// <summary>The sampled window (rock marked), and the layout after repair, floors and room plan.</summary>
        public int[] raw, grid;
        public readonly RepairReport repairs = new RepairReport();
        public LayoutStats before, after;
        public long sampleMs;
        public int seedsPlaced;
        /// <summary>Rock (and water) cells of the window the model built on: mined out or bridged (condition models with
        /// digDepth > 0, or dig models).</summary>
        public int dug;
        /// <summary>The rooms input given to the model (HasRooms models; null = unknown).</summary>
        public int[] roomCounts;
        /// <summary>The room program (GenerateOptions.colonists); grid already carries its room types.</summary>
        public RoomPlan plan;
        /// <summary>FloorPlanner: model floor cells dropped outside rooms, path cells paved.</summary>
        public int floorDropped, floorPaved;
        /// <summary>GenerateOptions.raw: grid is the sampled window, unrepaired; the placer skips furniture.</summary>
        public bool isRaw;
    }

    /// <summary>
    /// Generates a layout the size of the model's window (see docs/HISTORY.md, 2026-10-28 and 2026-11-04):
    /// - Only real obstacles are fixed: as empty for v1 models, through the condition grid (rock 1, other obstacles 2)
    ///   for models that have one. There is no fixed-empty ring around the square.
    /// - Optional seeds: a few wall fragments fixed in the middle of the window for the model to complete; the main
    ///   density control.
    /// - LayoutRepair then fixes the structure, and FloorPlanner replaces the model's outdoor floor with paths between doors.
    /// - With GenerateOptions.colonists, RoomPlanner gives the rooms a base program; layouts are resampled until one takes
    ///   all of it (up to planAttempts).
    /// No game dependencies.
    /// </summary>
    public static class LayoutGenerator
    {
        const int SeedSpacing = 8;
        /// <summary>Seeds stay this far inside the window edge.</summary>
        const int SeedMargin = 6;

        /// <param name="blocked">window cells that must stay empty and unbuilt (water, marsh, off the map); null for none</param>
        /// <param name="rock">window cells of natural rock; null for none. They stay rock in the result (Categories.Rock),
        /// except where repair has to put a door through them.</param>
        public static GeneratedLayout Generate(LayoutModel model, Categories cats, GenerateOptions options, Random rng,
            bool[] blocked = null, bool[] rock = null)
        {
            GeneratedLayout best = null;
            bool plan = (options.colonists.HasValue || options.program != null) && !options.raw;
            int attempts = plan ? Math.Max(1, options.planAttempts) : 1;
            for (int a = 1; a <= attempts; a++)
            {
                GeneratedLayout layout = GenerateOnce(model, cats, options, rng, blocked, rock);
                if (!plan)
                    return layout;
                layout.plan = options.program != null
                    ? RoomPlanner.Plan(layout.grid, layout.size, cats, options.program)
                    : RoomPlanner.Plan(layout.grid, layout.size, cats, options.colonists.Value);
                if (layout.plan == null)
                    return layout;
                layout.plan.attempts = a;
                if (best == null || layout.plan.requiredMissing < best.plan.requiredMissing
                    || (layout.plan.requiredMissing == best.plan.requiredMissing && layout.plan.missing.Count < best.plan.missing.Count))
                    best = layout;
                if (layout.plan.Complete)
                    break;
            }
            return best;
        }

        static GeneratedLayout GenerateOnce(LayoutModel model, Categories cats, GenerateOptions options, Random rng,
            bool[] blocked, bool[] rock)
        {
            int w = model.Size;
            bool RockIn(int x, int z) => x >= 0 && z >= 0 && x < w && z < w && rock != null && rock[z * w + x];
            // for the shell, cells beyond the window edge count as rock, so the edge doesn't make a face
            bool RockOrOff(int x, int z) => x < 0 || z < 0 || x >= w || z >= w || RockIn(x, z);
            var fixedCells = new int[w * w];
            var noSeed = new bool[w * w];
            int[] cond = null;
            bool[] diggable = null;
            if (model.HasCondition)
            {
                cond = new int[w * w];
                // dig models (v8) choose where to build into rock and water themselves: all of it is diggable
                diggable = model.Dig ? (rock != null ? (bool[])rock.Clone() : new bool[w * w]) : DigZone(rock, blocked, w, options.digDepth);
            }
            for (int i = 0; i < fixedCells.Length; i++)
            {
                int x = i % w, z = i / w;
                if (cond != null)
                {
                    fixedCells[i] = -1;
                    if (rock != null && rock[i])
                        // dig models see the rock as rock (1) and may still build there; older ones get the dig zone as free
                        cond[i] = model.Dig || !diggable[i] ? 1 : 0;
                    else if (blocked != null && blocked[i])
                        cond[i] = 2;
                }
                else if (rock != null && rock[i])
                {
                    // the shell: rock with open ground beside it (the window edge doesn't count)
                    bool face = !RockOrOff(x - 1, z) || !RockOrOff(x + 1, z) || !RockOrOff(x, z - 1) || !RockOrOff(x, z + 1);
                    fixedCells[i] = options.rockShell && face ? cats.wall : cats.empty;
                }
                else
                    fixedCells[i] = blocked != null && blocked[i] ? cats.empty : -1;
                // seeds keep a one-cell gap from rock and stay off blocked cells
                noSeed[i] = (blocked != null && blocked[i])
                    || RockIn(x, z) || RockIn(x - 1, z) || RockIn(x + 1, z) || RockIn(x, z - 1) || RockIn(x, z + 1);
            }

            var layout = new GeneratedLayout { size = w };
            foreach (List<int> seed in ScatterSeeds(rng, options, w, SeedMargin, w - SeedMargin, noSeed))
            {
                foreach (int cell in seed)
                    fixedCells[cell] = cats.wall;
                layout.seedsPlaced++;
            }

            var extraBias = new float[model.meta.numClasses];
            if (!options.allowBridges && cats.bridge >= 0)
                extraBias[cats.bridge] = -30f;
            if (cats.door >= 0)
                extraBias[cats.door] += options.doorBias;
            if (!options.defense)
                foreach (int c in new[] { cats.cover, cats.trap, cats.turret })
                    if (c >= 0)
                        extraBias[c] = -30f;
            if (model.HasRooms && options.roomsInput && options.program != null && !options.raw)
                layout.roomCounts = model.RoomCounts(options.program.ConvertAll(r => r.category));
            var watch = Stopwatch.StartNew();
            layout.raw = model.Sample(rng, fixedCells: fixedCells, steps: options.steps, extraBias: extraBias, cond: cond,
                density: options.density,
                whole: options.whole, edgeLabels: options.edgeLabels, quality: options.quality,
                rooms: layout.roomCounts, known: LayoutModel.KnownTrue, digBias: options.digBias);
            layout.sampleMs = watch.ElapsedMilliseconds;
            // rock stays rock, except free (diggable) rock cells the model built on: those are mined out
            if (rock != null)
                for (int i = 0; i < rock.Length; i++)
                    if (rock[i])
                    {
                        if (diggable != null && diggable[i] && layout.raw[i] != cats.empty)
                            layout.dug++;
                        else
                            layout.raw[i] = Categories.Rock;
                    }

            layout.before = LayoutStats.Of(layout.raw, w, cats);
            if (options.raw)
            {
                layout.isRaw = true;
                layout.grid = (int[])layout.raw.Clone();
                layout.after = layout.before;
                return layout;
            }
            layout.grid = LayoutRepair.Repair(layout.raw, w, cats, layout.repairs);
            if (!options.defense)
                RemoveDefense(layout.grid, cats);
            if (options.pathFloors)
                FloorPlanner.Pave(layout.grid, w, cats, out layout.floorDropped, out layout.floorPaved);
            layout.after = LayoutStats.Of(layout.grid, w, cats);
            return layout;
        }

        /// <summary>
        /// Rock cells within depth 4-steps of open ground (cells that are neither rock nor blocked), as the eroded-away
        /// outer layers in train/eval_v2.py's dig variant. The window edge doesn't count as open.
        /// </summary>
        /// <summary>Empties cover, trap and turret cells (before FloorPlanner, which lays the outdoor floor anyway).</summary>
        static void RemoveDefense(int[] grid, Categories cats)
        {
            for (int i = 0; i < grid.Length; i++)
                if (grid[i] >= 0 && (grid[i] == cats.cover || grid[i] == cats.trap || grid[i] == cats.turret))
                    grid[i] = cats.empty;
        }

        static bool[] DigZone(bool[] rock, bool[] blocked, int w, int depth)
        {
            var zone = new bool[w * w];
            if (rock == null || depth <= 0)
                return zone;
            var dist = new int[w * w];
            var queue = new Queue<int>();
            for (int i = 0; i < dist.Length; i++)
            {
                bool open = !rock[i] && (blocked == null || !blocked[i]);
                dist[i] = open ? 0 : int.MaxValue;
                if (open)
                    queue.Enqueue(i);
            }
            while (queue.Count > 0)
            {
                int cell = queue.Dequeue();
                if (dist[cell] >= depth)
                    continue;
                foreach (int next in LayoutGrid.Neighbours4(cell, w))
                    if (rock[next] && dist[next] == int.MaxValue)
                    {
                        dist[next] = dist[cell] + 1;
                        zone[next] = true;
                        queue.Enqueue(next);
                    }
            }
            return zone;
        }

        /// <summary>Seeds (lists of window cells) inside [lo, hi), anchors at least SeedSpacing apart, never on blocked cells.</summary>
        static IEnumerable<List<int>> ScatterSeeds(Random rng, GenerateOptions options, int w, int lo, int hi, bool[] blocked)
        {
            var anchors = new List<(int x, int z)>();
            for (int tries = 0; anchors.Count < options.seeds && tries < 1000; tries++)
            {
                int cx = rng.Next(lo + 1, hi - 1), cz = rng.Next(lo + 1, hi - 1);
                if (anchors.Exists(a => Math.Abs(a.x - cx) + Math.Abs(a.z - cz) < SeedSpacing))
                    continue;
                SeedShape shape = options.shape == SeedShape.Mixed
                    ? (anchors.Count % 2 == 0 ? SeedShape.Corner : SeedShape.Diagonal)
                    : options.shape;
                List<(int x, int z)> cells = Shape(rng, shape, cx, cz);
                if (!cells.TrueForAll(c => c.x >= lo && c.z >= lo && c.x < hi && c.z < hi && (blocked == null || !blocked[c.z * w + c.x])))
                    continue;
                anchors.Add((cx, cz));
                yield return cells.ConvertAll(c => c.z * w + c.x);
            }
        }

        static List<(int x, int z)> Shape(Random rng, SeedShape shape, int cx, int cz)
        {
            int dx = rng.Next(2) == 0 ? -1 : 1, dz = rng.Next(2) == 0 ? -1 : 1;
            var cells = new List<(int x, int z)> { (cx, cz) };
            switch (shape)
            {
                case SeedShape.Corner:
                    int armZ = rng.Next(3, 6), armX = rng.Next(3, 6);
                    for (int i = 1; i < armZ; i++)
                        cells.Add((cx, cz + dz * i));
                    for (int i = 1; i < armX; i++)
                        cells.Add((cx + dx * i, cz));
                    break;
                case SeedShape.Diagonal:
                    cells.Add((cx + dx, cz + dz));
                    break;
                case SeedShape.Staircase:
                    int x = cx, z = cz, length = rng.Next(5, 8);
                    for (int i = 0; i < length - 1; i++)
                    {
                        if (i % 2 == 0)
                            x += dx;
                        else
                            z += dz;
                        cells.Add((x, z));
                    }
                    break;
            }
            return cells;
        }
    }
}
