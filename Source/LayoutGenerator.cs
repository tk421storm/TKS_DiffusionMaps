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

    public class GenerateOptions
    {
        public int size = 36;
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
        /// and dig into rock (docs/HISTORY.md, v2 evaluation).
        /// </summary>
        public int digDepth = 3;
        /// <summary>Models with a density input: structure-share bucket 0 (sparse) to K-1 (dense); null = unknown.</summary>
        public int? density;

        public override string ToString() =>
            (seeds == 0 ? "no seeds" : $"{seeds} {shape} seed{(seeds > 1 ? "s" : "")}") + (density.HasValue ? $", density {density}" : "");
    }

    public class GeneratedLayout
    {
        public int size;
        /// <summary>Crop offset inside the model window.</summary>
        public int ox, oz;
        public int[] window;
        /// <summary>The crop before and after repair.</summary>
        public int[] raw, grid;
        public readonly RepairReport repairs = new RepairReport();
        public LayoutStats before, after;
        public long sampleMs;
        public int seedsPlaced;
        /// <summary>Rock cells of the window the model built on (mined out; condition models with digDepth > 0).</summary>
        public int dug;
    }

    /// <summary>
    /// Generates a size x size layout with the model (see docs/HISTORY.md, 2026-10-28):
    /// - Only real obstacles are fixed: as empty for v1 models, through the condition grid (rock 1, other obstacles 2)
    ///   for models that have one. There is no fixed-empty ring around the square.
    /// - Optional seeds: a few wall fragments fixed in the middle of the window for the model to complete; the main
    ///   density control.
    /// - The square is cut from the model window where it cuts the fewest walls, always containing all seeds.
    /// - LayoutRepair then fixes the structure.
    /// No game dependencies.
    /// </summary>
    public static class LayoutGenerator
    {
        const int SeedSpacing = 8;
        /// <summary>Seeds stay this far inside the centred square, so the crop can still shift to avoid cutting buildings.</summary>
        const int SeedMargin = 6;

        /// <param name="blocked">window cells that must stay empty and unbuilt (water, marsh, off the map); null for none</param>
        /// <param name="rock">window cells of natural rock; null for none. They stay rock in the result (Categories.Rock),
        /// except where repair has to put a door through them.</param>
        /// <param name="cropFits">whether a crop at window offset (ox, oz) may be used; null for any</param>
        public static GeneratedLayout Generate(LayoutModel model, Categories cats, GenerateOptions options, Random rng,
            bool[] blocked = null, bool[] rock = null, Func<int, int, bool> cropFits = null)
        {
            int w = model.Size, size = options.size, lo = (w - size) / 2;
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
                diggable = DigZone(rock, blocked, w, options.digDepth);
            }
            for (int i = 0; i < fixedCells.Length; i++)
            {
                int x = i % w, z = i / w;
                if (cond != null)
                {
                    fixedCells[i] = -1;
                    if (rock != null && rock[i])
                        cond[i] = diggable[i] ? 0 : 1;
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

            var layout = new GeneratedLayout { size = size };
            int minX = w, minZ = w, maxX = -1, maxZ = -1;
            foreach (List<int> seed in ScatterSeeds(rng, options, w, lo + SeedMargin, lo + size - SeedMargin, noSeed))
            {
                foreach (int cell in seed)
                {
                    fixedCells[cell] = cats.wall;
                    minX = Math.Min(minX, cell % w); maxX = Math.Max(maxX, cell % w);
                    minZ = Math.Min(minZ, cell / w); maxZ = Math.Max(maxZ, cell / w);
                }
                layout.seedsPlaced++;
            }

            float[] extraBias = null;
            if (!options.allowBridges && cats.bridge >= 0)
            {
                extraBias = new float[model.meta.numClasses];
                extraBias[cats.bridge] = -30f;
            }
            var watch = Stopwatch.StartNew();
            layout.window = model.Sample(rng, fixedCells: fixedCells, extraBias: extraBias, cond: cond, density: options.density);
            layout.sampleMs = watch.ElapsedMilliseconds;
            // rock stays rock, except free (diggable) rock cells the model built on: those are mined out
            if (rock != null)
                for (int i = 0; i < rock.Length; i++)
                    if (rock[i])
                    {
                        if (diggable != null && diggable[i] && layout.window[i] != cats.empty)
                            layout.dug++;
                        else
                            layout.window[i] = Categories.Rock;
                    }

            // the crop must contain every seed cell
            bool Fits(int ox, int oz) => (cropFits == null || cropFits(ox, oz))
                && (layout.seedsPlaced == 0 || (ox <= minX && oz <= minZ && ox + size > maxX && oz + size > maxZ));
            layout.ox = layout.oz = lo;
            BestCrop(layout.window, w, size, cats, Fits, ref layout.ox, ref layout.oz);
            layout.raw = LayoutGrid.Crop(layout.window, w, layout.ox, layout.oz, size);
            layout.before = LayoutStats.Of(layout.raw, size, cats);
            layout.grid = LayoutRepair.Repair(layout.window, w, layout.ox, layout.oz, size, cats, layout.repairs);
            layout.after = LayoutStats.Of(layout.grid, size, cats);
            return layout;
        }

        /// <summary>
        /// Rock cells within depth 4-steps of open ground (cells that are neither rock nor blocked), as the eroded-away
        /// outer layers in train/eval_v2.py's dig variant. The window edge doesn't count as open.
        /// </summary>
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

        /// <summary>The crop with the most structure and the fewest wall lines cut by its edge (as train/inpaint_test.py).</summary>
        static void BestCrop(int[] window, int w, int size, Categories cats, Func<int, int, bool> cropFits, ref int bestX, ref int bestZ)
        {
            // keeps the given (centred) offset if no crop fits
            int bestScore = int.MinValue;
            for (int oz = 0; oz <= w - size; oz++)
                for (int ox = 0; ox <= w - size; ox++)
                {
                    if (!cropFits(ox, oz))
                        continue;
                    int inside = 0;
                    for (int z = 0; z < size; z++)
                        for (int x = 0; x < size; x++)
                            if (cats.Built(window[(oz + z) * w + ox + x]))
                                inside++;
                    int score = inside - 3 * CutCells(window, w, ox, oz, size, cats);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestX = ox;
                        bestZ = oz;
                    }
                }
        }

        /// <summary>Wall-like cells on the crop border with a wall-like neighbour just outside the crop.</summary>
        static int CutCells(int[] window, int w, int ox, int oz, int size, Categories cats)
        {
            bool WL(int x, int z) => cats.Built(LayoutGrid.At(window, w, x, z));
            int n = 0;
            for (int i = 0; i < size; i++)
            {
                if (WL(ox + i, oz) && WL(ox + i, oz - 1)) n++;
                if (WL(ox + i, oz + size - 1) && WL(ox + i, oz + size)) n++;
                if (WL(ox, oz + i) && WL(ox - 1, oz + i)) n++;
                if (WL(ox + size - 1, oz + i) && WL(ox + size, oz + i)) n++;
            }
            return n;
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
