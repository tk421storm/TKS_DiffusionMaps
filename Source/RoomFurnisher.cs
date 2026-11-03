using System;
using System.Collections.Generic;
using System.Linq;
using RimWorld;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// A basic furniture pass over a built layout: the least a room needs for the game to give it the role its model type
    /// means (one bed for a bedroom, two for barracks, a fueled stove for a kitchen). Nothing is placed by the model yet.
    /// Each piece goes against a wall where it can, never next to a door, and must leave the room's open cells connected,
    /// with its interaction cell free. A room with no spot for its piece stays empty.
    /// </summary>
    public static class RoomFurnisher
    {
        /// <summary>Pieces to place: the first def that exists and fits is used for each of the count copies.</summary>
        class Piece
        {
            public readonly string[] defs;
            public readonly int count;

            public Piece(int count, params string[] defs)
            {
                this.count = count;
                this.defs = defs;
            }
        }

        /// <summary>
        /// bathroom and utility have no vanilla role and are left empty. The worship role needs an altar tied to an ideoligion,
        /// so the temple's altar is a stand-in that won't give the label.
        /// </summary>
        static readonly Dictionary<string, Piece> Furniture = new Dictionary<string, Piece>
        {
            { "bedroom", new Piece(1, "Bed", "SleepingSpot") },
            { "barracks", new Piece(2, "Bed", "SleepingSpot") },
            { "nursery", new Piece(2, "Crib") },
            { "hospital", new Piece(1, "HospitalBed") },
            { "kitchen", new Piece(1, "FueledStove") },
            { "dining", new Piece(1, "Table2x2c", "Table1x2c") },
            { "rec", new Piece(1, "HorseshoesPin") },
            { "workshop", new Piece(1, "HandTailoringBench", "TableSculpting") },
            { "lab", new Piece(1, "SimpleResearchBench") },
            { "storage", new Piece(1, "Shelf") },
            { "freezer", new Piece(1, "Shelf") },
            { "barn", new Piece(1, "AnimalBed", "AnimalSleepingSpot") },
            { "crypt", new Piece(1, "Sarcophagus") },
            { "temple", new Piece(1, "Altar_Small") },
        };

        /// <summary>The role the game should show for a type; types not listed have no expected role.</summary>
        static readonly Dictionary<string, string> ExpectedRoles = new Dictionary<string, string>
        {
            { "bedroom", "Bedroom" }, { "barracks", "Barracks" }, { "nursery", "Nursery" }, { "hospital", "Hospital" },
            { "kitchen", "Kitchen" }, { "dining", "DiningRoom" }, { "rec", "RecRoom" }, { "workshop", "Workshop" },
            { "lab", "Laboratory" }, { "storage", "Storeroom" }, { "freezer", "Storeroom" }, { "barn", "Barn" }, { "crypt", "Tomb" },
        };

        /// <summary>One room with furniture: its type and a cell inside it, for checking the role afterwards.</summary>
        public struct FurnishedRoom
        {
            public string type;
            public IntVec3 cell;
        }

        class Room
        {
            public Map map;
            public CellRect rect;
            public int[] grid, label;
            public int size, id;
            public Categories cats;
            public bool[] occupied, reserved;

            public int Index(IntVec3 c)
            {
                int x = c.x - rect.minX, z = c.z - rect.minZ;
                return x < 0 || z < 0 || x >= size || z >= size ? -1 : z * size + x;
            }

            public IntVec3 Cell(int i) => new IntVec3(rect.minX + i % size, 0, rect.minZ + i / size);

            /// <summary>Open floor of this room that a pawn can cross.</summary>
            public bool Walkable(int i) =>
                i >= 0 && label[i] == id && !occupied[i] && grid[i] != cats.fence && grid[i] != cats.turret;

            public bool NextToDoor(int i) => LayoutGrid.Neighbours4(i, size).Any(nb => grid[nb] == cats.door);
        }

        public static void Furnish(Map map, LayoutPlacer.Result result, Faction faction, Categories cats, ThingDef wallStuff,
            LayoutGrid.Regions regions, int maxRoom, int seed)
        {
            int n = result.layout.size;
            int[] grid = result.layout.grid;
            var random = new Random(seed);
            var occupied = new bool[grid.Length];
            var reserved = new bool[grid.Length];
            var cellsByRoom = new Dictionary<int, List<int>>();
            for (int i = 0; i < grid.Length; i++)
                if (regions.Enclosed(i) && regions.area[regions.label[i]] <= maxRoom && cats.RoomType(grid[i]))
                {
                    if (!cellsByRoom.TryGetValue(regions.label[i], out List<int> list))
                        cellsByRoom[regions.label[i]] = list = new List<int>();
                    list.Add(i);
                }

            foreach (var pair in cellsByRoom.OrderBy(p => p.Key))
            {
                // a leaky room can hold several types; the most common one names it
                string type = cats.Name(pair.Value.GroupBy(i => grid[i]).OrderByDescending(g => g.Count()).ThenBy(g => g.Key).First().Key);
                if (!Furniture.TryGetValue(type, out Piece piece))
                    continue;
                var room = new Room { map = map, rect = result.rect, grid = grid, label = regions.label, size = n, id = pair.Key, cats = cats, occupied = occupied, reserved = reserved };
                int placed = 0;
                for (int copy = 0; copy < piece.count; copy++)
                {
                    bool done = false;
                    foreach (string defName in piece.defs)
                    {
                        ThingDef def = DefDatabase<ThingDef>.GetNamedSilentFail(defName);
                        if (def != null && Place(room, def, pair.Value, random, faction, wallStuff, result))
                        {
                            done = true;
                            break;
                        }
                    }
                    if (done)
                        placed++;
                }
                if (placed < piece.count)
                    result.Count("no space in " + type);
                if (placed > 0)
                    result.furnished.Add(new FurnishedRoom { type = type, cell = room.Cell(pair.Value[0]) });
            }
        }

        static bool Place(Room room, ThingDef def, List<int> cells, Random random, Faction faction, ThingDef wallStuff, LayoutPlacer.Result result)
        {
            // tie: random order
            var spots = new List<(int score, int tie, IntVec3 c, Rot4 rot, CellRect rect)>();
            Rot4[] rotations = def.rotatable ? new[] { Rot4.North, Rot4.East, Rot4.South, Rot4.West } : new[] { Rot4.North };
            foreach (int i in cells)
                foreach (Rot4 rot in rotations)
                {
                    IntVec3 c = room.Cell(i);
                    CellRect rect = GenAdj.OccupiedRect(c, rot, def.Size);
                    if (Fits(room, def, rect))
                        spots.Add((WallScore(room, rect, rot), random.Next(), c, rot, rect));
                }
            foreach (var spot in spots.OrderByDescending(s => s.score).ThenBy(s => s.tie))
            {
                int interaction = -1;
                if (def.hasInteractionCell)
                {
                    interaction = room.Index(ThingUtility.InteractionCellWhenAt(def, spot.c, spot.rot, room.map));
                    if (!room.Walkable(interaction) || spot.rect.Contains(room.Cell(interaction)))
                        continue;
                }
                if (!LeavesRoomConnected(room, spot.rect))
                    continue;
                LayoutPlacer.Spawn(def, wallStuff, spot.c, room.map, faction, result, spot.rot);
                foreach (IntVec3 c in spot.rect)
                    room.occupied[room.Index(c)] = true;
                if (interaction >= 0)
                    room.reserved[interaction] = true;
                return true;
            }
            return false;
        }

        static bool Fits(Room room, ThingDef def, CellRect rect)
        {
            TerrainAffordanceDef needed = def.terrainAffordanceNeeded;
            foreach (IntVec3 c in rect)
            {
                int i = room.Index(c);
                if (i < 0 || room.label[i] != room.id || !room.cats.RoomType(room.grid[i]) || room.occupied[i] || room.reserved[i] || room.NextToDoor(i))
                    return false;
                if (c.GetEdifice(room.map) != null)
                    return false;
                if (needed != null && !c.GetTerrain(room.map).affordances.Contains(needed))
                    return false;
            }
            return true;
        }

        /// <summary>Walls touching the piece, with a large bonus for one behind it: bed heads and benches then face the room.</summary>
        static int WallScore(Room room, CellRect rect, Rot4 rot)
        {
            bool Blocked(IntVec3 c)
            {
                int i = room.Index(c);
                return i >= 0 && room.cats.Blocking(room.grid[i]);
            }

            int score = 0;
            foreach (IntVec3 c in rect)
            {
                foreach (IntVec3 offset in GenAdj.CardinalDirections)
                    if (!rect.Contains(c + offset) && Blocked(c + offset))
                        score++;
                IntVec3 behind = c + rot.FacingCell;
                if (!rect.Contains(behind) && Blocked(behind))
                    score += 8;
            }
            return score;
        }

        /// <summary>With the piece in rect, the room's walkable cells must stay one connected area that touches the piece.</summary>
        static bool LeavesRoomConnected(Room room, CellRect rect)
        {
            bool Free(int i) => room.Walkable(i) && !rect.Contains(room.Cell(i));
            int total = 0, start = -1;
            for (int i = 0; i < room.grid.Length; i++)
                if (Free(i))
                {
                    total++;
                    if (start < 0)
                        start = i;
                }
            if (start < 0)
                return false;
            var seen = new HashSet<int> { start };
            var queue = new Queue<int>();
            queue.Enqueue(start);
            while (queue.Count > 0)
                foreach (int next in LayoutGrid.Neighbours4(queue.Dequeue(), room.size))
                    if (Free(next) && seen.Add(next))
                        queue.Enqueue(next);
            if (seen.Count != total)
                return false;
            foreach (IntVec3 c in rect)
                foreach (IntVec3 offset in GenAdj.CardinalDirections)
                {
                    int i = room.Index(c + offset);
                    if (i >= 0 && !rect.Contains(c + offset) && Free(i))
                        return true;
                }
            return false;
        }

        /// <summary>
        /// "kitchen 3/3, dining 1/2 (RecRoom)": for each type, how many furnished rooms have the role the game should give them,
        /// and the other roles found.
        /// </summary>
        public static string RoleReport(Map map, LayoutPlacer.Result result)
        {
            map.regionAndRoomUpdater.TryRebuildDirtyRegionsAndRooms();
            var parts = new List<string>();
            foreach (var group in result.furnished.GroupBy(r => r.type).OrderBy(g => g.Key))
            {
                if (!ExpectedRoles.TryGetValue(group.Key, out string expected))
                    continue;
                var roles = group.Select(r => r.cell.GetRoom(map)?.Role?.defName ?? "no room").ToList();
                string others = string.Join(", ", roles.Where(r => r != expected).GroupBy(r => r).Select(g => $"{g.Key} {g.Count()}"));
                parts.Add($"{group.Key} {roles.Count(r => r == expected)}/{roles.Count}" + (others.Length > 0 ? $" ({others})" : ""));
            }
            return parts.Count > 0 ? string.Join(", ", parts) : "none";
        }
    }
}
