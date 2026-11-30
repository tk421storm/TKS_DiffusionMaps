using System.Collections.Generic;
using System.Linq;

namespace DiffusionMaps
{
    /// <summary>What a repair pass changed.</summary>
    public class RepairReport
    {
        public int diagonalFills, straysRemoved, gapDoors, leaksClosed, pocketsFilled, looseToCover, misplacedDoors, addedDoors,
            rockDoors, doorsMerged, unresolvedRooms;

        public override string ToString() =>
            $"{diagonalFills} diagonal joints filled, {straysRemoved} stray walls removed, " +
            $"{gapDoors} gaps made doors, {leaksClosed} room leaks closed, {pocketsFilled} pockets filled, {looseToCover} loose wall cells cleared (cover, removed when defense is off), {misplacedDoors} misplaced doors removed, " +
            $"{addedDoors} doors added ({rockDoors} mined through rock), {doorsMerged} side-by-side doors walled, {unresolvedRooms} rooms still unreachable";
    }

    /// <summary>
    /// Fixes the model's structural slips on a layout, the guarantees vanilla's generator gives by construction:
    /// no corner-to-corner wall joints (they don't seal a room in RimWorld),
    /// no lone wall pieces, no sealed pockets, and every room reachable through doors. Since v3 also: room-type areas leaking
    /// to the outside through gaps of up to 3 cells are closed, loose walls that border no room become cover, doors outside
    /// a wall line go, and doors side by side between the same two areas become one. No game dependencies.
    /// Natural rock (Categories.Rock) counts as wall and is never removed; a door goes through rock only when a room has
    /// no other way out (the cell is then mined).
    /// </summary>
    public static class LayoutRepair
    {
        /// <param name="grid">the sampled window (left unchanged; the repaired copy is returned)</param>
        /// <param name="n">window side</param>
        public static int[] Repair(int[] grid, int n, Categories cats, RepairReport report)
        {
            int[] g = (int[])grid.Clone();
            FillDiagonalJoints(g, n, cats, report);
            RemoveStrays(g, n, cats, report);
            GapsToDoors(g, n, cats, report);
            CloseLeaks(g, n, cats, report);
            FillPockets(g, n, cats, report);
            LooseWallsToCover(g, n, cats, report);
            MisplacedDoors(g, n, cats, report);
            ConnectRooms(g, n, cats, report);
            MergeDoors(g, n, cats, report);
            report.unresolvedRooms = InaccessibleRegions(g, n, cats).Count;
            return g;
        }

        static bool Open(Categories cats, int v) => !cats.WallLike(v);

        /// <summary>
        /// Two wall-like cells touching only corner to corner leave a diagonal leak. Fill one of the two open cells: the
        /// one that doesn't make a 2x2 block of built wall (a doubled-up lump), then the one outside rooms so no room loses
        /// floor space; the fill matches fences when both are fences.
        /// </summary>
        static void FillDiagonalJoints(int[] g, int n, Categories cats, RepairReport report)
        {
            for (int pass = 0; pass < 3; pass++)
            {
                bool changed = false;
                var regions = LayoutGrid.Label(g, n, v => Open(cats, v));
                for (int z = 0; z < n - 1; z++)
                    for (int x = 0; x < n - 1; x++)
                    {
                        int i = z * n + x;
                        int a = i, b = i + 1, c = i + n, d = i + n + 1;
                        if (cats.WallLike(g[a]) && cats.WallLike(g[d]) && Open(cats, g[b]) && Open(cats, g[c]))
                            changed |= Fill(g, n, regions, b, c, g[a], g[d], cats, report);
                        else if (cats.WallLike(g[b]) && cats.WallLike(g[c]) && Open(cats, g[a]) && Open(cats, g[d]))
                            changed |= Fill(g, n, regions, a, d, g[b], g[c], cats, report);
                    }
                if (!changed)
                    break;
            }
        }

        static bool Fill(int[] g, int n, LayoutGrid.Regions regions, int p, int q, int wallA, int wallB, Categories cats,
            RepairReport report)
        {
            int Cost(int i) => (MakesBlock(g, n, i, cats) ? 2 : 0) + (regions.Enclosed(i) ? 1 : 0);
            int pick = Cost(q) < Cost(p) ? q : p;
            g[pick] = wallA == cats.fence && wallB == cats.fence ? cats.fence : cats.wall;
            report.diagonalFills++;
            return true;
        }

        /// <summary>Would a wall at i complete a 2x2 block of built wall (rock doesn't count)?</summary>
        static bool MakesBlock(int[] g, int n, int i, Categories cats)
        {
            bool Built(int x, int z) => x >= 0 && z >= 0 && x < n && z < n && g[z * n + x] != Categories.Rock && cats.WallLike(g[z * n + x]);
            int cx = i % n, cz = i / n;
            for (int dx = -1; dx <= 1; dx += 2)
                for (int dz = -1; dz <= 1; dz += 2)
                    if (Built(cx + dx, cz) && Built(cx, cz + dz) && Built(cx + dx, cz + dz))
                        return true;
            return false;
        }

        /// <summary>Wall-like cells with no wall-like neighbour become floor (if mostly surrounded by floor) or empty.</summary>
        static void RemoveStrays(int[] g, int n, Categories cats, RepairReport report)
        {
            for (int i = 0; i < g.Length; i++)
            {
                if (!cats.WallLike(g[i]) || g[i] == Categories.Rock)
                    continue;
                int walls = 0, floors = 0, paving = cats.floor;
                foreach (int nb in LayoutGrid.Neighbours4(i, n))
                {
                    if (cats.WallLike(g[nb]))
                        walls++;
                    else if (cats.Paved(g[nb]))
                    {
                        floors++;
                        paving = g[nb];      // a room type continues its room
                    }
                }
                if (walls > 0)
                    continue;
                g[i] = floors >= 2 ? paving : cats.empty;
                report.straysRemoved++;
            }
        }

        /// <summary>
        /// A one-cell gap in a wall line whose closing would separate a room (of at least 3 cells) from the rest is
        /// usually a doorway: make it a door.
        /// </summary>
        static void GapsToDoors(int[] g, int n, Categories cats, RepairReport report)
        {
            for (int i = 0; i < g.Length; i++)
            {
                if (!Open(cats, g[i]) || !DoorSides(g, n, i, cats, c => cats.Blocking(c), out int s1, out int s2))
                    continue;
                int before = g[i];
                g[i] = cats.door;
                var regions = LayoutGrid.Label(g, n, v => Open(cats, v));
                int r1 = regions.label[s1], r2 = regions.label[s2];
                bool separates = r1 != r2 && ((regions.Enclosed(s1) && regions.area[r1] >= 3) || (regions.Enclosed(s2) && regions.area[r2] >= 3));
                if (separates)
                    report.gapDoors++;
                else
                    g[i] = before;
            }
        }

        /// <summary>Gaps up to this many cells wide in a room's walls are closed.</summary>
        const int MaxLeak = 3;

        /// <summary>
        /// Room-type areas the model left open to the outside. A leak is a straight run of 1 to MaxLeak open cells with a
        /// wall, door or rock at both ends, room-type cells on one side and other open cells (or the window edge) on the other;
        /// room cells on the window edge are leaks too. All leaks are closed at once; where the room side is then a closed room
        /// of at least 3 cells, mostly room-type cells, they stay closed: the middle of the first becomes a door if the room
        /// has none, the rest wall. The others open again.
        /// </summary>
        static void CloseLeaks(int[] g, int n, Categories cats, RepairReport report)
        {
            bool In(int x, int z) => x >= 0 && z >= 0 && x < n && z < n;
            bool End(int x, int z) => In(x, z) && cats.WallLike(g[z * n + x]);
            bool OpenAt(int x, int z) => In(x, z) && Open(cats, g[z * n + x]);
            (int x, int z) P(int axis, int line, int t) => axis == 0 ? (t, line) : (line, t);
            // +1: room-type cells only; -1: other open cells or off the grid only; 0: mixed or walled
            int Side(List<(int x, int z)> cells)
            {
                int typed = 0, other = 0;
                foreach (var (x, z) in cells)
                {
                    if (!In(x, z))
                        other++;
                    else if (cats.RoomType(g[z * n + x]))
                        typed++;
                    else if (Open(cats, g[z * n + x]))
                        other++;
                }
                return typed > 0 && other == 0 ? 1 : other > 0 && typed == 0 ? -1 : 0;
            }

            var leaks = new List<(List<int> cells, List<int> roomSide)>();
            for (int axis = 0; axis < 2; axis++)
                for (int line = 0; line < n; line++)
                {
                    int t = 0;
                    while (t < n)
                    {
                        var c0 = P(axis, line, t);
                        if (!OpenAt(c0.x, c0.z))
                        {
                            t++;
                            continue;
                        }
                        int first = t;
                        while (t < n && OpenAt(P(axis, line, t).x, P(axis, line, t).z))
                            t++;
                        var before = P(axis, line, first - 1);
                        var after = P(axis, line, t);
                        if (t - first > MaxLeak || !End(before.x, before.z) || !End(after.x, after.z))
                            continue;
                        var run = new List<(int x, int z)>();
                        for (int k = first; k < t; k++)
                            run.Add(P(axis, line, k));
                        var sideA = run.Select(c => axis == 0 ? (x: c.x, z: c.z - 1) : (x: c.x - 1, z: c.z)).ToList();
                        var sideB = run.Select(c => axis == 0 ? (x: c.x, z: c.z + 1) : (x: c.x + 1, z: c.z)).ToList();
                        int a = Side(sideA), b = Side(sideB);
                        if (a * b != -1)
                            continue;
                        var room = a == 1 ? sideA : sideB;
                        leaks.Add((run.Select(c => c.z * n + c.x).ToList(), room.Select(c => c.z * n + c.x).ToList()));
                    }
                }
            for (int i = 0; i < g.Length; i++)
            {
                int x = i % n, z = i / n;
                if ((x == 0 || z == 0 || x == n - 1 || z == n - 1) && cats.RoomType(g[i]))
                    leaks.Add((new List<int> { i }, LayoutGrid.Neighbours4(i, n).Where(nb => cats.RoomType(g[nb])).ToList()));
            }
            if (leaks.Count == 0)
                return;

            var old = new Dictionary<int, int>();
            foreach (var leak in leaks)
                foreach (int c in leak.cells)
                    if (!old.ContainsKey(c))
                    {
                        old[c] = g[c];
                        g[c] = cats.wall;
                    }
            var regions = LayoutGrid.Label(g, n, v => Open(cats, v));
            var typed = new int[regions.count + 1];
            var hasDoor = new bool[regions.count + 1];
            for (int i = 0; i < g.Length; i++)
            {
                if (regions.label[i] > 0 && cats.RoomType(g[i]))
                    typed[regions.label[i]]++;
                if (g[i] == cats.door)
                    foreach (int nb in LayoutGrid.Neighbours4(i, n))
                        hasDoor[regions.label[nb]] = true;
            }
            bool IsRoom(int id) => id > 0 && !regions.outside[id] && regions.area[id] >= 3 && 2 * typed[id] >= regions.area[id];
            var closed = new HashSet<int>();
            foreach (var leak in leaks)
            {
                var rooms = leak.roomSide.Select(c => regions.label[c]).Where(IsRoom).Distinct().ToList();
                if (rooms.Count == 0)
                    continue;
                closed.UnionWith(leak.cells);
                report.leaksClosed++;
                int mid = leak.cells[leak.cells.Count / 2];
                if (!hasDoor[rooms[0]] && DoorSides(g, n, mid, cats, c => cats.WallLike(c), out _, out _))
                {
                    g[mid] = cats.door;
                    foreach (int r in rooms)
                        hasDoor[r] = true;
                }
            }
            foreach (var pair in old)
                if (!closed.Contains(pair.Key))
                    g[pair.Key] = pair.Value;
        }

        /// <summary>Loose wall fragments up to this many cells become cover, as do lines up to this long hanging off a room.</summary>
        const int MaxLooseFragment = 12;

        /// <summary>
        /// Built walls (with vents, embrasures and doors) that border no room, by their 8 neighbours: whole fragments of up to
        /// MaxLooseFragment cells, and lines of up to that length hanging off a room's wall or rock (doors in them included).
        /// They become cover (sandbags or barricades in game): in real bases such pieces are mostly defensive lines. Doors
        /// among them become gaps (floor if mostly beside floor, else empty). Larger structures that enclose nothing stay;
        /// rock and fences stay.
        /// </summary>
        static void LooseWallsToCover(int[] g, int n, Categories cats, RepairReport report)
        {
            var regions = LayoutGrid.Label(g, n, v => Open(cats, v));
            bool Piece(int v) => v == cats.wall || v == cats.mounted || v == cats.embrasure || v == cats.door;
            bool NearRoom(int i)
            {
                int x = i % n, z = i / n;
                for (int dz = -1; dz <= 1; dz++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int xx = x + dx, zz = z + dz;
                        if (xx >= 0 && zz >= 0 && xx < n && zz < n && regions.Enclosed(zz * n + xx))
                            return true;
                    }
                return false;
            }
            void Clear(int i)
            {
                report.looseToCover++;
                if (g[i] != cats.door && cats.cover >= 0)
                {
                    g[i] = cats.cover;
                    return;
                }
                int floors = 0, paving = cats.floor;
                foreach (int nb in LayoutGrid.Neighbours4(i, n))
                    if (cats.Paved(g[nb]))
                    {
                        floors++;
                        paving = g[nb];
                    }
                g[i] = floors >= 2 ? paving : cats.empty;
            }

            var seen = new bool[g.Length];
            for (int start = 0; start < g.Length; start++)
            {
                if (seen[start] || !Piece(g[start]))
                    continue;
                var part = new List<int> { start };
                seen[start] = true;
                bool keep = false;
                for (int k = 0; k < part.Count; k++)
                {
                    int c = part[k];
                    keep |= NearRoom(c);
                    foreach (int nb in LayoutGrid.Neighbours4(c, n))
                    {
                        if (g[nb] == Categories.Rock || g[nb] == cats.fence)
                            keep = true;
                        else if (!seen[nb] && Piece(g[nb]))
                        {
                            seen[nb] = true;
                            part.Add(nb);
                        }
                    }
                }
                if (!keep && part.Count <= MaxLooseFragment)
                    foreach (int c in part)
                        Clear(c);
            }

            // lines hanging off a room: walk from each dead-end tip along its line (through doors) until a cell beside a room
            // or rock; a junction or a long walk means it is part of a larger structure
            var hanging = new List<int>();
            for (int tip = 0; tip < g.Length; tip++)
            {
                if (g[tip] != cats.wall && g[tip] != cats.mounted && g[tip] != cats.embrasure)
                    continue;
                if (NearRoom(tip) || LayoutGrid.Neighbours4(tip, n).Count(nb => cats.WallLike(g[nb])) != 1)
                    continue;
                var walked = new List<int> { tip };
                int prev = -1, cell = tip;
                bool attached = false;
                while (walked.Count <= MaxLooseFragment)
                {
                    var next = LayoutGrid.Neighbours4(cell, n).Where(nb => nb != prev && cats.WallLike(g[nb])).ToList();
                    if (next.Count != 1)
                        break;
                    prev = cell;
                    cell = next[0];
                    if (NearRoom(cell) || g[cell] == Categories.Rock)
                    {
                        attached = true;
                        break;
                    }
                    walked.Add(cell);
                }
                if (attached && walked.Count <= MaxLooseFragment)
                    hanging.AddRange(walked);
            }
            foreach (int i in hanging.Distinct())
                Clear(i);
        }

        /// <summary>
        /// Doors outside a wall line (open on both axes, or walled on one side only, such as two doors side by side) become
        /// wall when two or more wall-like cells touch them, else open ground. ConnectRooms then adds doors where a room
        /// needs one.
        /// </summary>
        static void MisplacedDoors(int[] g, int n, Categories cats, RepairReport report)
        {
            for (int i = 0; i < g.Length; i++)
            {
                if (g[i] != cats.door || InWallLine(g, n, i % n, i / n, cats))
                    continue;
                int walls = 0, floors = 0, paving = cats.floor;
                foreach (int nb in LayoutGrid.Neighbours4(i, n))
                {
                    if (cats.WallLike(g[nb]))
                        walls++;
                    else if (cats.Paved(g[nb]))
                    {
                        floors++;
                        paving = g[nb];
                    }
                }
                g[i] = walls >= 2 ? cats.wall : floors >= 2 ? paving : cats.empty;
                report.misplacedDoors++;
            }
        }

        /// <summary>
        /// Doors within 2 cells of each other that join the same two areas (all outside areas, and off the grid, count as
        /// one, so two doors between outside areas also merge): all but the first become wall. The kept door joins the same areas, so nothing becomes unreachable.
        /// </summary>
        static void MergeDoors(int[] g, int n, Categories cats, RepairReport report)
        {
            var regions = LayoutGrid.Label(g, n, v => Open(cats, v));
            int Key(int x, int z)
            {
                if (x < 0 || z < 0 || x >= n || z >= n)
                    return 0;
                int id = regions.label[z * n + x];
                return id > 0 && regions.outside[id] ? 0 : id;
            }
            var kept = new List<(int cell, int a, int b)>();
            for (int i = 0; i < g.Length; i++)
            {
                if (g[i] != cats.door)
                    continue;
                int x = i % n, z = i / n;
                var sides = new List<int>();
                foreach (var (dx, dz) in new[] { (1, 0), (-1, 0), (0, 1), (0, -1) })
                {
                    int xx = x + dx, zz = z + dz;
                    bool off = xx < 0 || zz < 0 || xx >= n || zz >= n;
                    if (off || Open(cats, g[zz * n + xx]))
                    {
                        int k = Key(xx, zz);
                        if (!sides.Contains(k))
                            sides.Add(k);
                    }
                }
                if (sides.Count < 1 || sides.Count > 2)
                    continue;
                int a = sides.Min(), b = sides.Max();
                if (kept.Exists(k => k.a == a && k.b == b && System.Math.Abs(k.cell % n - x) <= 2 && System.Math.Abs(k.cell / n - z) <= 2))
                {
                    g[i] = cats.wall;
                    report.doorsMerged++;
                }
                else
                    kept.Add((i, a, b));
            }
        }

        /// <summary>Enclosed regions of 1-2 cells with no door (typically inside double walls) are filled with wall.</summary>
        static void FillPockets(int[] g, int n, Categories cats, RepairReport report)
        {
            var regions = LayoutGrid.Label(g, n, v => Open(cats, v));
            var withDoor = new HashSet<int>();
            for (int i = 0; i < g.Length; i++)
                if (g[i] == cats.door)
                    foreach (int nb in LayoutGrid.Neighbours4(i, n))
                        withDoor.Add(regions.label[nb]);
            for (int i = 0; i < g.Length; i++)
            {
                int id = regions.label[i];
                if (id > 0 && !regions.outside[id] && regions.area[id] <= 2 && !withDoor.Contains(id))
                {
                    g[i] = cats.wall;
                    report.pocketsFilled++;
                }
            }
        }

        /// <summary>
        /// Adds doors until every room can be reached from outside: one door at a time, in a wall or fence cell between an
        /// unreachable room and a reachable area (outside preferred). If a room borders no reachable area directly, it is
        /// connected to a neighbouring room instead, which a later iteration connects onwards. Rock is used last.
        /// </summary>
        static void ConnectRooms(int[] g, int n, Categories cats, RepairReport report)
        {
            for (int iteration = 0; iteration < 64; iteration++)
            {
                List<int> unreachable = InaccessibleRegions(g, n, cats, out LayoutGrid.Regions regions, out bool[] reachable);
                if (unreachable.Count == 0)
                    return;
                var stuck = new HashSet<int>(unreachable);
                int best = -1, bestRank = int.MaxValue;
                for (int i = 0; i < g.Length; i++)
                {
                    if (g[i] != cats.wall && g[i] != cats.fence && g[i] != Categories.Rock)
                        continue;
                    if (!DoorSides(g, n, i, cats, c => cats.WallLike(c), out int s1, out int s2))
                        continue;
                    int r1 = regions.label[s1], r2 = regions.label[s2];
                    if (r1 == r2 || (!stuck.Contains(r1) && !stuck.Contains(r2)))
                        continue;
                    int other = stuck.Contains(r1) ? r2 : r1;
                    // rank: 0 = opens to the outside, 1 = to a reachable room, 2 = to another unreachable room;
                    // the same through rock ranks after all built walls
                    int rank = (regions.outside[other] ? 0 : reachable[other] ? 1 : 2) + (g[i] == Categories.Rock ? 3 : 0);
                    if (rank < bestRank)
                    {
                        best = i;
                        bestRank = rank;
                        if (rank == 0)
                            break;
                    }
                }
                if (best < 0)
                    return;
                if (g[best] == Categories.Rock)
                    report.rockDoors++;
                g[best] = cats.door;
                report.addedDoors++;
            }
        }

        /// <summary>
        /// True when cell i could hold a door: wall on both sides along one axis (as judged by isWall), and open cells
        /// inside the grid on both sides along the other. s1 and s2 are those two open cells.
        /// </summary>
        static bool DoorSides(int[] g, int n, int i, Categories cats, System.Func<int, bool> isWall, out int s1, out int s2)
        {
            int x = i % n, z = i / n;
            s1 = s2 = -1;
            bool InGridOpen(int xx, int zz) => xx >= 0 && zz >= 0 && xx < n && zz < n && Open(cats, g[zz * n + xx]);
            bool W(int xx, int zz) => xx >= 0 && zz >= 0 && xx < n && zz < n && isWall(g[zz * n + xx]);
            if (W(x - 1, z) && W(x + 1, z) && InGridOpen(x, z - 1) && InGridOpen(x, z + 1))
            {
                s1 = i - n;
                s2 = i + n;
                return true;
            }
            if (W(x, z - 1) && W(x, z + 1) && InGridOpen(x - 1, z) && InGridOpen(x + 1, z))
            {
                s1 = i - 1;
                s2 = i + 1;
                return true;
            }
            return false;
        }

        /// <summary>Door test as in train/metrics.py: wall-like on both sides along one axis, open on both along the other.</summary>
        public static bool InWallLine(int[] g, int n, int x, int z, Categories cats)
        {
            bool WL(int xx, int zz) => cats.WallLike(LayoutGrid.At(g, n, xx, zz));
            return (WL(x - 1, z) && WL(x + 1, z) && !WL(x, z - 1) && !WL(x, z + 1))
                || (WL(x, z - 1) && WL(x, z + 1) && !WL(x - 1, z) && !WL(x + 1, z));
        }

        public static List<int> InaccessibleRegions(int[] g, int n, Categories cats) => InaccessibleRegions(g, n, cats, out _, out _);

        /// <summary>
        /// Enclosed regions that can't be reached from outside: regions are linked through doors (a door joins the regions
        /// on its open sides), starting from the regions that touch the grid edge.
        /// </summary>
        static List<int> InaccessibleRegions(int[] g, int n, Categories cats, out LayoutGrid.Regions regions, out bool[] reachable)
        {
            var r = LayoutGrid.Label(g, n, v => Open(cats, v));
            var links = new List<int>[r.count + 1];
            for (int id = 0; id <= r.count; id++)
                links[id] = new List<int>();
            var touching = new List<int>(4);
            for (int i = 0; i < g.Length; i++)
            {
                if (g[i] != cats.door)
                    continue;
                touching.Clear();
                foreach (int nb in LayoutGrid.Neighbours4(i, n))
                    if (r.label[nb] > 0 && !touching.Contains(r.label[nb]))
                        touching.Add(r.label[nb]);
                foreach (int a in touching)
                    foreach (int b in touching)
                        if (a != b)
                            links[a].Add(b);
            }
            var seen = new bool[r.count + 1];
            var queue = new Queue<int>();
            for (int id = 1; id <= r.count; id++)
                if (r.outside[id])
                {
                    seen[id] = true;
                    queue.Enqueue(id);
                }
            while (queue.Count > 0)
                foreach (int next in links[queue.Dequeue()])
                    if (!seen[next])
                    {
                        seen[next] = true;
                        queue.Enqueue(next);
                    }
            var result = new List<int>();
            for (int id = 1; id <= r.count; id++)
                if (!seen[id])
                    result.Add(id);
            regions = r;
            reachable = seen;
            return result;
        }
    }
}
