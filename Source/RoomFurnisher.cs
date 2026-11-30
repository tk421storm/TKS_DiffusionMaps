using System;
using System.Collections.Generic;
using System.Linq;
using RimWorld;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// Furniture for a built layout. With the furniture model (v5, FurnitureModel) each room is first filled by the model
    /// (FurnitureFromModel); the rules then add what a room still lacks for the role its type means.
    /// The rules alone: the least a room needs for the game to give it that role (one bed for a bedroom, two for barracks,
    /// a fueled stove for a kitchen).
    /// Each piece goes against a wall where it can, never next to a door, and must leave the room's open cells connected,
    /// with its interaction cell free. A room with no spot for its piece stays empty.
    /// With a room plan (RoomPlanner) the plan names each room and sets the beds of barracks and prisons; prison beds are
    /// flagged for prisoners.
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
        /// bathroom has no vanilla role and is left empty; utility (no role either) gets a battery for now. The worship role
        /// needs an altar tied to an ideoligion, so the temple's altar is a stand-in that won't give the label. Barracks and
        /// prison counts are the defaults when there is no plan.
        /// </summary>
        static readonly Dictionary<string, Piece> Furniture = new Dictionary<string, Piece>
        {
            { "bedroom", new Piece(1, "Bed", "SleepingSpot") },
            { "barracks", new Piece(2, "Bed", "SleepingSpot") },
            { "prison", new Piece(RoomPlanner.PrisonBeds, "Bed", "SleepingSpot") },
            { "utility", new Piece(1, "Battery") },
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
            { "prison", "PrisonBarracks" },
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

        /// <param name="model">the furniture model, or null for the rule pass only</param>
        public static void Furnish(Map map, LayoutPlacer.Result result, Faction faction, Categories cats, ThingDef wallStuff,
            LayoutGrid.Regions regions, int maxRoom, int seed, FurnitureModel model = null)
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

            RoomPlan plan = result.layout.plan;
            // a leaky room can hold several types; the most common one names it
            string TypeOf(int label, List<int> cells) => plan?.ForRegion(label)?.type
                ?? cats.Name(cells.GroupBy(i => grid[i]).OrderByDescending(g => g.Count()).ThenBy(g => g.Key).First().Key);

            // what the brief asks a room to hold goes in first, so it gets the space
            var briefPieces = new Dictionary<int, int>();
            foreach (var pair in cellsByRoom.OrderBy(p => p.Key))
            {
                ProgramRoom want = plan?.ForRegion(pair.Key)?.request;
                if (want == null || want.things.Count == 0)
                    continue;
                var room = new Room { map = map, rect = result.rect, grid = grid, label = regions.label, size = n, id = pair.Key, cats = cats, occupied = occupied, reserved = reserved };
                briefPieces[pair.Key] = PlaceBriefThings(room, want, pair.Value, random, faction, wallStuff, result);
                if (briefPieces[pair.Key] > 0)
                    result.furnished.Add(new FurnishedRoom { type = want.category, cell = room.Cell(pair.Value[0]) });
            }
            map.regionAndRoomUpdater.TryRebuildDirtyRegionsAndRooms();

            var modelPieces = new Dictionary<int, int>();
            if (model != null)
            {
                foreach (var pair in cellsByRoom.OrderBy(p => p.Key))
                {
                    string type = TypeOf(pair.Key, pair.Value);
                    var room = new Room { map = map, rect = result.rect, grid = grid, label = regions.label, size = n, id = pair.Key, cats = cats, occupied = occupied, reserved = reserved };
                    // a brief room's beds are its sleepers': once they are there the model adds no more
                    PlannedRoom planned = plan?.ForRegion(pair.Key);
                    bool noBeds = planned?.request != null && planned.beds > 0 && Beds(room, pair.Value) >= planned.beds;
                    modelPieces[pair.Key] = FurnitureFromModel(model, room, type, pair.Value, random, faction, wallStuff, result, noBeds);
                    if (modelPieces[pair.Key] > 0 && !briefPieces.ContainsKey(pair.Key))
                        result.furnished.Add(new FurnishedRoom { type = type, cell = room.Cell(pair.Value[0]) });
                }
                map.regionAndRoomUpdater.TryRebuildDirtyRegionsAndRooms();
            }

            // the rules: what a room still needs for its role
            foreach (var pair in cellsByRoom.OrderBy(p => p.Key))
            {
                PlannedRoom planned = plan?.ForRegion(pair.Key);
                string type = TypeOf(pair.Key, pair.Value);
                if (!Furniture.TryGetValue(type, out Piece piece))
                    continue;
                int count = planned != null && planned.beds > 0 ? planned.beds : piece.count;
                var room = new Room { map = map, rect = result.rect, grid = grid, label = regions.label, size = n, id = pair.Key, cats = cats, occupied = occupied, reserved = reserved };
                bool fromModel = modelPieces.TryGetValue(pair.Key, out int fromModelCount) && fromModelCount > 0;
                bool fromBrief = briefPieces.TryGetValue(pair.Key, out int briefCount) && briefCount > 0;
                if (planned?.request != null && planned.beds > 0)
                    count = Math.Max(0, planned.beds - Beds(room, pair.Value));
                if (fromModel || fromBrief)
                {
                    string role = room.Cell(pair.Value[0]).GetRoom(map)?.Role?.defName;
                    bool roleOk = ExpectedRoles.TryGetValue(type, out string expected)
                        ? role == expected || (type == "prison" && role == "PrisonCell")
                        : true;
                    // beds the program asks for count what the model already placed
                    if (planned != null && planned.beds > 0)
                        count = Math.Max(0, planned.beds - Beds(room, pair.Value));
                    else if (roleOk)
                        count = 0;
                    if (roleOk && count == 0)
                    {
                        result.Count(fromBrief ? "role from the brief" : "role from the model");
                        continue;
                    }
                    if (!roleOk)
                        result.Count("rules add to model room");
                }
                int placed = 0;
                for (int copy = 0; copy < count; copy++)
                {
                    Thing thing = null;
                    foreach (string defName in piece.defs)
                    {
                        ThingDef def = DefDatabase<ThingDef>.GetNamedSilentFail(defName);
                        if (def != null && (thing = Place(room, def, pair.Value, random, faction, wallStuff, result)) != null)
                            break;
                    }
                    if (thing == null)
                        continue;
                    placed++;
                    if (type == "prison" && thing is Building_Bed bed)
                        bed.ForPrisoners = true;
                }
                if (placed < count)
                    result.Count("no space in " + type);
                if (placed > 0 && !fromModel && !fromBrief)
                    result.furnished.Add(new FurnishedRoom { type = type, cell = room.Cell(pair.Value[0]) });
            }
        }

        static int Beds(Room room, List<int> cells) => cells.Select(i => room.Cell(i).GetFirstThing<Building_Bed>(room.map))
            .Where(b => b != null).Distinct().Count(b => b.def.building.bed_humanlike);

        /// <summary>
        /// A brief room's things: largest first, seats last and beside a table where there is one. Ideology buildings are
        /// tied to the faction's precept, so altars count for its ideoligion. Returns pieces placed.
        /// </summary>
        static int PlaceBriefThings(Room room, ProgramRoom want, List<int> cells, Random random, Faction faction, ThingDef wallStuff,
            LayoutPlacer.Result result)
        {
            int placed = 0;
            var things = want.things.Select(t => (def: DefDatabase<ThingDef>.GetNamedSilentFail(t.def), t.count)).Where(t => t.def != null)
                .OrderBy(t => t.def.building?.isSittable == true).ThenByDescending(t => t.def.Size.x * t.def.Size.z).ToList();
            foreach (var (def, count) in things)
                for (int copy = 0; copy < count; copy++)
                {
                    bool seat = def.building?.isSittable == true;
                    Thing thing;
                    try
                    {
                        thing = (seat ? PlaceSeat(room, def, cells, random, faction, wallStuff, result) : null)
                            ?? Place(room, def, cells, random, faction, wallStuff, result);
                        Precept_Building precept = faction?.ideos?.PrimaryIdeo?.PreceptsListForReading.OfType<Precept_Building>()
                            .FirstOrDefault(p => p.ThingDef == def);
                        CompStyleable style = thing?.TryGetComp<CompStyleable>();
                        if (precept != null && style != null)
                            style.SourcePrecept = precept;
                    }
                    catch (Exception e)
                    {
                        Log.Warning($"[DiffusionMaps] brief: placing {def.defName} failed: {e.Message}");
                        result.Count("brief: spawn failed " + def.defName);
                        break;
                    }
                    if (thing == null)
                    {
                        // seats are as many as fit
                        if (!seat)
                            result.Count("brief: no space for " + def.defName);
                        continue;
                    }
                    placed++;
                    result.Count("brief pieces");
                }
            return placed;
        }

        /// <summary>A seat on a free cell beside an eating surface in the room, facing it; null if there is none.</summary>
        static Thing PlaceSeat(Room room, ThingDef def, List<int> cells, Random random, Faction faction, ThingDef wallStuff,
            LayoutPlacer.Result result)
        {
            foreach (int i in cells.OrderBy(_ => random.Next()).ToList())
            {
                IntVec3 c = room.Cell(i);
                if (!Fits(room, def, CellRect.SingleCell(c)))
                    continue;
                for (int r = 0; r < 4; r++)
                {
                    var rot = new Rot4(r);
                    Building table = (c + rot.FacingCell).GetEdifice(room.map);
                    if (table != null && table.def.surfaceType == SurfaceType.Eat)
                    {
                        Thing seat = LayoutPlacer.Spawn(def, wallStuff, c, room.map, faction, result, rot);
                        room.occupied[i] = true;
                        return seat;
                    }
                }
            }
            return null;
        }

        /// <summary>Rooms larger than this (bounding box side) are left to the rules: the model's training set stops at 30.</summary>
        const int ModelMaxSide = 30;

        /// <summary>Rooms of at least this many cells that come out empty are sampled again (types meant to be empty excepted).</summary>
        const int MinCellsToRetry = 12;
        const int SparseCells = 20;
        static readonly HashSet<string> EmptyTypes = new HashSet<string> { "room_empty", "hallway" };

        /// <summary>Per class, the defs loaded in this game that the faction may have, with their weights.</summary>
        static readonly Dictionary<(string, TechLevel), List<(ThingDef def, FurnitureModel.ClassDef info)>> defCache =
            new Dictionary<(string, TechLevel), List<(ThingDef, FurnitureModel.ClassDef)>>();

        static List<(ThingDef def, FurnitureModel.ClassDef info)> DefsFor(FurnitureModel model, string cls, Faction faction)
        {
            TechLevel tech = faction?.def.techLevel ?? TechLevel.Ultra;
            if (defCache.TryGetValue((cls, tech), out var list))
                return list;
            list = new List<(ThingDef, FurnitureModel.ClassDef)>();
            if (model.classDefs.TryGetValue(cls, out FurnitureModel.ClassDef[] defs))
                foreach (FurnitureModel.ClassDef d in defs)
                {
                    ThingDef def = DefDatabase<ThingDef>.GetNamedSilentFail(d.def);
                    if (def == null || def.category != ThingCategory.Building || def.IsFrame || def.IsBlueprint)
                        continue;
                    if (def.researchPrerequisites != null && def.researchPrerequisites.Any(r => r.techLevel > tech))
                        continue;
                    // Hospitality's guest beds: making one a prison or medical bed swaps it for another bed mid-build
                    // (crash); guest status is the player's switch anyway
                    if (def.thingClass != null && typeof(Building_Bed).IsAssignableFrom(def.thingClass) && def.thingClass.Name.Contains("Guest"))
                        continue;
                    list.Add((def, d));
                }
            defCache[(cls, tech)] = list;
            return list;
        }

        /// <summary>
        /// The furniture model's pieces for one room. Each piece gets a def of its class whose footprint (at the anchor,
        /// with the model's rotation) lies within the cells the model gave the piece; the largest such def wins, ties by
        /// weighted chance. The piece must also fit the map (free cells, terrain), keep its interaction cell free, not put
        /// an impassable thing next to a door, and leave the room's open floor connected. Returns pieces placed.
        /// </summary>
        static int FurnitureFromModel(FurnitureModel model, Room room, string type, List<int> cells, Random random, Faction faction,
            ThingDef wallStuff, LayoutPlacer.Result result, bool noBeds = false)
        {
            Categories cats = room.cats;
            int[] cond = model.Window(room.size, cells, i => cats.Blocking(room.grid[i]), i => room.grid[i] == cats.door,
                i => room.label[i] == room.id, ModelMaxSide, out int x0, out int z0);
            if (cond == null)
            {
                result.Count("model: room too large");
                return 0;
            }
            var watch = System.Diagnostics.Stopwatch.StartNew();
            List<FurnitureModel.Piece> pieces = model.Sample(random, cond, model.RoomTypeIndex(type), out int[] tokens);
            // the sampler leaves about 1 in 5 larger rooms empty or nearly so (real rooms: 1 in 10; real rooms hold about a
            // piece per 7-8 cells): a room with fewer than one piece per SparseCells gets up to two more tries, the
            // fullest is kept
            int wanted = Math.Max(1, cells.Count / SparseCells);
            for (int retry = 0; retry < 2 && pieces.Count < wanted && cells.Count >= MinCellsToRetry && !EmptyTypes.Contains(type); retry++)
            {
                List<FurnitureModel.Piece> again = model.Sample(random, cond, model.RoomTypeIndex(type), out int[] againTokens);
                result.Count("model: sparse room resampled");
                if (again.Count > pieces.Count)
                {
                    pieces = again;
                    tokens = againTokens;
                }
            }
            result.furnitureMs += watch.ElapsedMilliseconds;
            result.furnitureRooms++;
            if (result.furnitureSamples.Count < 6)
                result.furnitureSamples.Add($"{type} ({cells.Count} cells):\n{model.Render(tokens, cond)}");
            int w = model.Size, placed = 0;
            // window cell -> layout cell, -1 outside the layout
            int ToLayout(int wi)
            {
                int x = x0 + wi % w, z = z0 + wi / w;
                return x < 0 || z < 0 || x >= room.size || z >= room.size ? -1 : z * room.size + x;
            }
            foreach (FurnitureModel.Piece p in pieces)
            {
                var own = new HashSet<int>();
                foreach (int wi in p.cells)
                {
                    int li = ToLayout(wi);
                    if (li >= 0)
                        own.Add(li);
                }
                var defs = DefsFor(model, p.ClassName, faction);
                if (noBeds && defs.Count > 0 && defs[0].def.IsBed)
                    continue;
                if (defs.Count == 0)
                {
                    result.Count("model: no def for " + p.ClassName);
                    continue;
                }
                int anchor = ToLayout(p.anchor);
                if (anchor < 0)
                    continue;
                IntVec3 at = room.Cell(anchor);
                // weighted random order (keys u^(1/w)) by how often each def stands in this room type, then the largest
                // footprint that fits
                string dataType = FurnitureModel.DataRoomType(type);
                var order = defs.Select(d => (d.def, key: Math.Pow(random.NextDouble(), 1.0 / Math.Max(d.info.WeightIn(dataType), 1e-6f))))
                    .OrderByDescending(d => d.key).Select(d => d.def).ToList();
                (ThingDef def, Rot4 rot, CellRect rect, int interaction) best = (null, default, default, -1);
                foreach (ThingDef def in order)
                {
                    Rot4 rot = def.rotatable ? new Rot4(p.rot) : Rot4.North;
                    // wall attachments (wall lamps and the like) need a wall in the cell they face: without one the
                    // game's power code crashes on them. The model's rotation first, else any that faces a wall.
                    if (def.building != null && def.building.isAttachment)
                    {
                        Rot4 facing = rot;
                        if (GenConstruct.GetWallAttachedTo(at, facing, room.map) == null)
                            facing = Enumerable.Range(0, 4).Select(r => new Rot4(r))
                                .FirstOrDefault(r => GenConstruct.GetWallAttachedTo(at, r, room.map) != null);
                        if (GenConstruct.GetWallAttachedTo(at, facing, room.map) == null)
                            continue;
                        rot = facing;
                    }
                    CellRect rect = GenAdj.OccupiedRect(at, rot, def.Size);
                    if (best.def != null && rect.Area <= best.rect.Area)
                        continue;
                    if (!rect.Cells.All(c => own.Contains(room.Index(c))) || !ModelFits(room, def, rect))
                        continue;
                    int interaction = -1;
                    if (def.hasInteractionCell)
                    {
                        interaction = room.Index(ThingUtility.InteractionCellWhenAt(def, at, rot, room.map));
                        if (interaction < 0 || room.label[interaction] != room.id || rect.Contains(room.Cell(interaction))
                            || (room.occupied[interaction] && Solid(room.Cell(interaction).GetEdifice(room.map)?.def)))
                            continue;
                    }
                    if (Solid(def) && !LeavesRoomConnected(room, rect))
                        continue;
                    best = (def, rot, rect, interaction);
                }
                if (best.def == null)
                {
                    result.Count("model: no def fits " + p.ClassName);
                    continue;
                }
                Thing thing;
                try
                {
                    thing = LayoutPlacer.Spawn(best.def, wallStuff, at, room.map, faction, result, best.rot);
                }
                catch (Exception e)
                {
                    // odd modded or DLC buildings (special spawn setup); the piece is skipped, the room goes on
                    Log.Warning($"[DiffusionMaps] furniture model: spawning {best.def.defName} failed: {e.Message}");
                    result.Count("model: spawn failed " + best.def.defName);
                    continue;
                }
                if (thing == null)
                    continue;
                foreach (IntVec3 c in best.rect)
                    room.occupied[room.Index(c)] = true;
                if (best.interaction >= 0)
                    room.reserved[best.interaction] = true;
                if (thing is Building_Bed bed)
                {
                    if (type == "prison" && bed.def.building.bed_humanlike)
                        bed.ForPrisoners = true;
                    else if (type == "hospital" && bed.def.building.bed_humanlike)
                        bed.Medical = true;
                }
                placed++;
                result.Count("model pieces");
            }
            return placed;
        }

        /// <summary>Things pawns can't walk through (chairs, lamps on tables and the like can share a reserved cell).</summary>
        static bool Solid(ThingDef def) => def != null && def.passability == Traversability.Impassable;

        static bool ModelFits(Room room, ThingDef def, CellRect rect)
        {
            TerrainAffordanceDef needed = def.terrainAffordanceNeeded;
            foreach (IntVec3 c in rect)
            {
                int i = room.Index(c);
                if (i < 0 || room.label[i] != room.id || room.occupied[i])
                    return false;
                if (Solid(def) && (room.reserved[i] || room.NextToDoor(i)))
                    return false;
                if (c.GetEdifice(room.map) != null)
                    return false;
                if (needed != null && !c.GetTerrain(room.map).affordances.Contains(needed))
                    return false;
            }
            return true;
        }

        /// <summary>The spawned piece, or null if it fits nowhere.</summary>
        static Thing Place(Room room, ThingDef def, List<int> cells, Random random, Faction faction, ThingDef wallStuff, LayoutPlacer.Result result)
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
                Thing thing = LayoutPlacer.Spawn(def, wallStuff, spot.c, room.map, faction, result, spot.rot);
                foreach (IntVec3 c in spot.rect)
                    room.occupied[room.Index(c)] = true;
                if (interaction >= 0)
                    room.reserved[interaction] = true;
                return thing;
            }
            return null;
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
