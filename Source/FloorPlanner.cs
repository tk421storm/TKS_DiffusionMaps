using System.Collections.Generic;
using System.Linq;

namespace DiffusionMaps
{
    /// <summary>
    /// Floor outside rooms follows the buildings instead of the model: the model's loose floor (about 3x the real share in
    /// v2b and v3) is dropped, except where walls or rock surround the cell on at least 3 of 4 sides within ShelterReach
    /// cells (inside leaky buildings, courtyards), and 1-wide paths are paved joining every door that opens to the outside. Paths prefer the
    /// cells where the model had floor, so its walkways survive where they connect doors. Rooms (enclosed areas up to
    /// RoomPlanner.MaxRoom cells) keep their floor and room types. Runs after repair. No game dependencies.
    /// </summary>
    public static class FloorPlanner
    {
        /// <summary>Path cost of a cell where the model had floor, and of any other open cell.</summary>
        const int OnModelFloor = 1, Elsewhere = 3;
        const int ShelterReach = 12;

        public static void Pave(int[] g, int n, Categories cats, out int dropped, out int paved)
        {
            dropped = paved = 0;
            var regions = LayoutGrid.Label(g, n, v => !cats.WallLike(v));
            bool InRoom(int i) => regions.Enclosed(i) && regions.area[regions.label[i]] <= RoomPlanner.MaxRoom;
            bool Sheltered(int i)
            {
                int x = i % n, z = i / n, sides = 0;
                foreach (var (dx, dz) in new[] { (1, 0), (-1, 0), (0, 1), (0, -1) })
                    for (int k = 1; k <= ShelterReach; k++)
                    {
                        int xx = x + dx * k, zz = z + dz * k;
                        if (xx < 0 || zz < 0 || xx >= n || zz >= n)
                            break;
                        if (cats.WallLike(g[zz * n + xx]))
                        {
                            sides++;
                            break;
                        }
                    }
                return sides >= 3;
            }
            var hadFloor = new bool[g.Length];
            var drop = new List<int>();
            for (int i = 0; i < g.Length; i++)
                if ((g[i] == cats.floor || g[i] == cats.bridge) && !InRoom(i))
                {
                    hadFloor[i] = true;
                    if (!Sheltered(i))
                        drop.Add(i);
                }
            foreach (int i in drop)
                {
                    g[i] = cats.empty;
                    dropped++;
                }
            // outdoor cells a path may use: open ground and leaky room cells, not cover, traps, turrets or fences
            bool Walk(int i) => regions.label[i] > 0 && !InRoom(i) && (g[i] == cats.empty || g[i] == cats.floor || cats.RoomType(g[i]));

            var aprons = new List<int>();
            for (int i = 0; i < g.Length; i++)
                if (g[i] == cats.door)
                    foreach (int nb in LayoutGrid.Neighbours4(i, n))
                        if (Walk(nb) && !aprons.Contains(nb))
                            aprons.Add(nb);
            if (aprons.Count == 0)
                return;

            var network = new HashSet<int> { aprons[0] };
            var path = new HashSet<int> { aprons[0] };
            var open = new HashSet<int>(aprons.Skip(1));
            while (open.Count > 0)
            {
                // Dijkstra from the whole network (costs are small, so a bucket queue) to the nearest unconnected apron
                var dist = new int[g.Length];
                var from = new int[g.Length];
                for (int i = 0; i < dist.Length; i++)
                {
                    dist[i] = int.MaxValue;
                    from[i] = -1;
                }
                var buckets = new List<List<int>>();
                void Push(int cell, int d)
                {
                    while (buckets.Count <= d)
                        buckets.Add(new List<int>());
                    buckets[d].Add(cell);
                }
                foreach (int c in network)
                {
                    dist[c] = 0;
                    Push(c, 0);
                }
                int reached = -1;
                for (int d = 0; d < buckets.Count && reached < 0; d++)
                    for (int k = 0; k < buckets[d].Count && reached < 0; k++)
                    {
                        int c = buckets[d][k];
                        if (dist[c] != d)
                            continue;
                        if (open.Contains(c))
                        {
                            reached = c;
                            break;
                        }
                        foreach (int nb in LayoutGrid.Neighbours4(c, n))
                        {
                            if (!Walk(nb))
                                continue;
                            int nd = d + (hadFloor[nb] ? OnModelFloor : Elsewhere);
                            if (nd < dist[nb])
                            {
                                dist[nb] = nd;
                                from[nb] = c;
                                Push(nb, nd);
                            }
                        }
                    }
                if (reached < 0)
                {
                    // the rest can't be reached outdoors (behind rock or another building): each keeps its apron
                    foreach (int c in open)
                        path.Add(c);
                    break;
                }
                open.Remove(reached);
                for (int c = reached; c >= 0 && !network.Contains(c); c = from[c])
                {
                    network.Add(c);
                    path.Add(c);
                }
            }
            foreach (int c in path)
                if (g[c] == cats.empty)
                {
                    g[c] = cats.floor;
                    paved++;
                }
        }
    }
}
