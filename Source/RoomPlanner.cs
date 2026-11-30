using System;
using System.Collections.Generic;
using System.Linq;

namespace DiffusionMaps
{
    /// <summary>One room a base must have (SettlementBrief.Program), as the planner needs it.</summary>
    public class ProgramRoom
    {
        public string label, category;
        /// <summary>Floor cells asked for; the planner settles for RoomPlanner.MinFit of it.</summary>
        public int cells, beds;
        public bool required = true;
        /// <summary>Furniture the room must hold, by def name.</summary>
        public readonly List<(string def, int count)> things = new List<(string, int)>();
    }

    /// <summary>One room of a plan: its region (a LayoutGrid.Rooms label), the type it ends up with and its beds.</summary>
    public class PlannedRoom
    {
        public int region, area, beds;
        public string type;
        /// <summary>The model's type for the room (its most common room-type cell); null if it had none.</summary>
        public string modelType;
        /// <summary>The program room it was given to; null without a program.</summary>
        public ProgramRoom request;
    }

    /// <summary>What RoomPlanner made of a layout.</summary>
    public class RoomPlan
    {
        public int colonists, beds, attempts = 1;
        public readonly List<PlannedRoom> rooms = new List<PlannedRoom>();
        public readonly List<string> missing = new List<string>();

        public bool Complete => missing.Count == 0;

        // with a program
        public int requested, requiredMissing, undersized;

        public PlannedRoom ForRegion(int region) => rooms.FirstOrDefault(r => r.region == region);

        /// <summary>Rooms whose type the plan changed.</summary>
        public int Relabelled => rooms.Count(r => r.type != r.modelType);

        public override string ToString()
        {
            var parts = rooms.GroupBy(r => r.type).OrderBy(g => g.Key).Select(g =>
                g.Key == "barracks" || g.Key == "prison" ? $"{g.Key} {g.Count()} ({string.Join("+", g.Select(r => r.beds))} beds)" : $"{g.Key} {g.Count()}");
            if (requested > 0)
                return $"{requested - missing.Count}/{requested} rooms of the brief ({requiredMissing} required missing, {undersized} under size), " +
                    $"beds {beds}/{colonists}" +
                    (missing.Count > 0 ? "; missing " + string.Join(", ", missing.GroupBy(m => m).Select(g => g.Count() > 1 ? $"{g.Key} x{g.Count()}" : g.Key)) : "") +
                    $"; attempt {attempts}";
            return $"beds {beds}/{colonists}: {string.Join(", ", parts)}; {Relabelled} of {rooms.Count} rooms relabelled" +
                (missing.Count > 0 ? "; missing " + string.Join(", ", missing) : "") + $"; attempt {attempts}";
        }
    }

    /// <summary>
    /// Gives a generated layout a complete base program after sampling and repair: one each of dining, kitchen, storage,
    /// prison (barracks with two prisoner beds) and utility (a battery), then sleeping for the colonists: bedrooms, and
    /// barracks when there are fewer rooms than colonists. Rooms are matched by size, by the model's own type and by
    /// neighbours (kitchen next to dining, storage next to kitchen). Only the room types change; walls and doors stay.
    /// Rooms left over keep the model's type, except spare bedrooms and barracks, which become rec rooms and workshops.
    /// Hallways are not used. Models without room types (v1) get no plan.
    /// No game dependencies.
    /// </summary>
    public static class RoomPlanner
    {
        /// <summary>Rooms larger than this stay unroofed (yards and courtyards) and get no type.</summary>
        public const int MaxRoom = 150;
        const int MinRoom = 4;
        const int MinBedroom = 6;
        /// <summary>Cells per barracks bed: the 1x2 bed and room to walk.</summary>
        const int CellsPerBed = 7;
        const int MaxBarracksBeds = 8;
        public const int PrisonBeds = 2;

        /// <summary>The rooms every base gets, in the order they are chosen.</summary>
        static readonly string[] Fixed = { "dining", "kitchen", "storage", "prison", "utility" };

        static readonly Dictionary<string, int> MinArea = new Dictionary<string, int>
        {
            { "dining", 9 }, { "kitchen", 6 }, { "storage", 6 }, { "prison", 8 }, { "utility", MinRoom },
        };

        class Room
        {
            public int region, area;
            public string modelType;
            public readonly HashSet<int> neighbours = new HashSet<int>();
            public PlannedRoom planned;
        }

        /// <summary>With a program, a room this share of the asked size still takes it.</summary>
        public const double MinFit = 0.75;

        /// <summary>The layout's rooms a type can go to (enclosed, MinRoom to MaxRoom cells), with model type and neighbours.</summary>
        static Dictionary<int, Room> FindRooms(int[] grid, int n, Categories cats, out LayoutGrid.Regions found)
        {
            LayoutGrid.Regions regions = LayoutGrid.Rooms(grid, n, cats);
            var rooms = new Dictionary<int, Room>();
            var typeCounts = new Dictionary<int, Dictionary<int, int>>();
            for (int i = 0; i < grid.Length; i++)
            {
                if (!regions.Enclosed(i))
                    continue;
                int id = regions.label[i], area = regions.area[id];
                if (area < MinRoom || area > MaxRoom)
                    continue;
                if (!rooms.ContainsKey(id))
                {
                    rooms[id] = new Room { region = id, area = area };
                    typeCounts[id] = new Dictionary<int, int>();
                }
                if (cats.RoomType(grid[i]))
                    typeCounts[id][grid[i]] = typeCounts[id].TryGetValue(grid[i], out int c) ? c + 1 : 1;
            }
            foreach (Room r in rooms.Values)
                if (typeCounts[r.region].Count > 0)
                    r.modelType = cats.Name(typeCounts[r.region].OrderByDescending(p => p.Value).ThenBy(p => p.Key).First().Key);
            // rooms are neighbours when one wall or door cell touches both
            for (int i = 0; i < grid.Length; i++)
            {
                if (!cats.Built(grid[i]))
                    continue;
                var touching = LayoutGrid.Neighbours4(i, n).Select(nb => regions.label[nb]).Where(rooms.ContainsKey).Distinct().ToList();
                foreach (int a in touching)
                    foreach (int b in touching)
                        if (a != b)
                            rooms[a].neighbours.Add(b);
            }
            found = regions;
            return rooms;
        }

        /// <summary>Lists the planned rooms and writes their types into the grid where they differ from the model's.</summary>
        static void Relabel(int[] grid, Categories cats, LayoutGrid.Regions regions, Dictionary<int, Room> rooms, RoomPlan plan)
        {
            foreach (Room r in rooms.Values.Where(r => r.planned != null).OrderBy(r => r.region))
            {
                plan.rooms.Add(r.planned);
                if (r.planned.type == r.modelType)
                    continue;
                int id = cats.Id(r.planned.type == "prison" ? "barracks" : r.planned.type);
                if (id < 0)
                    continue;
                for (int i = 0; i < grid.Length; i++)
                    if (regions.label[i] == r.region && (grid[i] == cats.empty || grid[i] == cats.floor || cats.RoomType(grid[i])))
                        grid[i] = id;
            }
        }

        /// <summary>
        /// Gives the layout's rooms to a program (a settlement brief): required rooms first, larger before smaller, each
        /// to the free room that suits it best by size, the model's own type and neighbours. A program room no free room
        /// can hold (MinFit of its size) is missing. Rooms left over keep the model's type, except spare sleeping rooms.
        /// Returns null for models without room types.
        /// </summary>
        public static RoomPlan Plan(int[] grid, int n, Categories cats, IReadOnlyList<ProgramRoom> program)
        {
            if (cats.Id("bedroom") < 0)
                return null;
            Dictionary<int, Room> rooms = FindRooms(grid, n, cats, out LayoutGrid.Regions regions);
            var plan = new RoomPlan { colonists = program.Sum(p => p.beds), requested = program.Count };
            var pool = rooms.Values.Where(r => r.modelType != "hallway").OrderBy(r => r.region).ToList();
            var chosen = new List<(string category, Room room)>();
            bool Near(Room r, string category) => chosen.Any(c => c.category == category && r.neighbours.Contains(c.room.region));

            foreach (ProgramRoom want in program.OrderByDescending(p => p.required).ThenByDescending(p => p.cells))
            {
                int least = Math.Max(MinRoom, (int)Math.Ceiling(want.cells * MinFit));
                Room best = null;
                double bestScore = double.MinValue;
                foreach (Room r in pool)
                {
                    if (r.area < least)
                        continue;
                    // too small costs more than too large; a large room is better left for a large request
                    double score = r.area < want.cells ? -(want.cells - r.area) : -(r.area - want.cells) / 3.0;
                    if (r.modelType == want.category)
                        score += 10;
                    if ((want.category == "kitchen" && Near(r, "dining")) || (want.category == "dining" && Near(r, "kitchen"))
                        || ((want.category == "storage" || want.category == "freezer") && Near(r, "kitchen")))
                        score += 10;
                    if (score > bestScore)
                    {
                        best = r;
                        bestScore = score;
                    }
                }
                if (best == null)
                {
                    plan.missing.Add(want.label);
                    if (want.required)
                        plan.requiredMissing++;
                    continue;
                }
                best.planned = new PlannedRoom { region = best.region, area = best.area, modelType = best.modelType, type = want.category, beds = want.beds, request = want };
                pool.Remove(best);
                chosen.Add((want.category, best));
                plan.beds += want.beds;
                if (best.area < want.cells)
                    plan.undersized++;
            }

            bool rec = false;
            foreach (Room r in pool)
            {
                string type = r.modelType;
                if (type == "bedroom" || type == "barracks")
                {
                    type = rec ? "storage" : "rec";
                    rec = true;
                }
                if (type != null)
                    r.planned = new PlannedRoom { region = r.region, area = r.area, modelType = r.modelType, type = type };
            }
            foreach (Room r in rooms.Values.Where(r => r.modelType == "hallway"))
                r.planned = new PlannedRoom { region = r.region, area = r.area, modelType = r.modelType, type = r.modelType };
            Relabel(grid, cats, regions, rooms, plan);
            return plan;
        }

        /// <summary>Plans the layout and relabels its room cells in place. Returns null for models without room types.</summary>
        public static RoomPlan Plan(int[] grid, int n, Categories cats, int colonists)
        {
            if (cats.Id("bedroom") < 0)
                return null;
            Dictionary<int, Room> rooms = FindRooms(grid, n, cats, out LayoutGrid.Regions regions);

            var plan = new RoomPlan { colonists = colonists };
            var pool = rooms.Values.Where(r => r.modelType != "hallway").OrderBy(r => r.region).ToList();
            var chosen = new Dictionary<string, Room>();
            void Assign(Room r, string type, int beds)
            {
                r.planned = new PlannedRoom { region = r.region, area = r.area, modelType = r.modelType, type = type, beds = beds };
                pool.Remove(r);
            }
            bool Next(Room r, string type) => chosen.TryGetValue(type, out Room other) && r.neighbours.Contains(other.region);
            int Is(Room r, params string[] types) => types.Contains(r.modelType) ? 1 : 0;

            foreach (string type in Fixed)
            {
                var candidates = pool.Where(r => r.area >= MinArea[type]).ToList();
                // one room always stays for sleeping
                if (candidates.Count == 0 || pool.Count <= 1)
                {
                    plan.missing.Add(type);
                    continue;
                }
                Room best = candidates.OrderByDescending(r => FixedScore(type, r, Next, Is)).ThenBy(r => r.region).First();
                Assign(best, type, type == "prison" ? PrisonBeds : 0);
                chosen[type] = best;
            }

            // sleeping: a bedroom per colonist while rooms last, then the largest become barracks
            var sleeping = pool.Where(r => r.area >= MinBedroom)
                .OrderByDescending(r => 8 * Is(r, "bedroom", "barracks") - Math.Abs(r.area - 12) / 2.0).ThenBy(r => r.region)
                .Take(colonists).ToList();
            foreach (Room r in sleeping)
                Assign(r, "bedroom", 1);
            int beds = sleeping.Count;
            foreach (Room r in sleeping.OrderByDescending(r => r.area).ThenBy(r => r.region))
            {
                if (beds >= colonists)
                    break;
                int add = Math.Min(Math.Min(MaxBarracksBeds, r.area / CellsPerBed), colonists - beds + 1);
                if (add < 2)
                    continue;
                r.planned.type = "barracks";
                r.planned.beds = add;
                beds += add - 1;
            }
            plan.beds = beds;
            if (beds < colonists)
                plan.missing.Add($"beds {beds}/{colonists}");

            // the rest keeps the model's type; spare sleeping rooms get something to do
            bool rec = false;
            foreach (Room r in pool.ToList())
            {
                string type = r.modelType;
                if (type == "bedroom" || type == "barracks")
                {
                    type = rec ? "workshop" : "rec";
                    rec = true;
                }
                if (type != null)
                    Assign(r, type, 0);
            }
            foreach (Room r in rooms.Values.Where(r => r.modelType == "hallway"))
                r.planned = new PlannedRoom { region = r.region, area = r.area, modelType = r.modelType, type = r.modelType };

            Relabel(grid, cats, regions, rooms, plan);
            return plan;
        }

        static double FixedScore(string type, Room r, Func<Room, string, bool> next, Func<Room, string[], int> isType)
        {
            switch (type)
            {
                case "dining":
                    return r.area + 8 * isType(r, new[] { "dining", "rec" });
                case "kitchen":
                    return -Math.Abs(r.area - 16) + (next(r, "dining") ? 12 : 0) + 8 * isType(r, new[] { "kitchen" });
                case "storage":
                    return Math.Min(r.area, 30) / 2.0 + (next(r, "kitchen") ? 12 : 0) + 8 * isType(r, new[] { "storage", "freezer" });
                case "prison":
                    return -Math.Abs(r.area - 12) + 6 * isType(r, new[] { "barracks", "bedroom" }) - (next(r, "dining") ? 6 : 0);
                default: // utility: the smallest room
                    return -r.area + 6 * isType(r, new[] { "utility" });
            }
        }
    }
}
