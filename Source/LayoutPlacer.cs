using System;
using System.Collections.Generic;
using System.Linq;
using RimWorld;
using RimWorld.BaseGen;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// The game side of a generated layout: marks rock and other obstacles for the generator, then clears the chosen square
    /// and builds floors, walls, doors, fences and vents, and roofs the rooms. Materials follow the faction the same way vanilla
    /// BaseGen picks them. v2 models add room types (each paved, hospitals and labs with sterile tile) and defences
    /// (embrasures as wall, sandbags or barricades, spike traps, mini-turrets). Rock under anything built or paved is mined first.
    /// Rooms then get basic furniture (RoomFurnisher).
    /// </summary>
    public static class LayoutPlacer
    {
        public class Result
        {
            public GeneratedLayout layout;
            /// <summary>Where the layout was built (the model's whole window).</summary>
            public CellRect rect;
            /// <summary>Cells in the requested square: natural rock, and other cells that can't be built on.</summary>
            /// <summary>water: bridgeable water and soft ground, given to the model as rock (WaterAsRock).</summary>
            public int rock, obstacles, water;
            /// <summary>Window cells of bridgeable water or soft ground; where the layout builds on one, a heavy bridge
            /// goes under it.</summary>
            public bool[] waterCells;
            public readonly Dictionary<string, int> placed = new Dictionary<string, int>();
            public readonly List<RoomFurnisher.FurnishedRoom> furnished = new List<RoomFurnisher.FurnishedRoom>();
            /// <summary>Furniture model: rooms sampled, time spent sampling, and ASCII pictures of the first few rooms.</summary>
            public int furnitureRooms;
            public long furnitureMs;
            public readonly List<string> furnitureSamples = new List<string>();
            public FurnitureModel furnitureModel;
            /// <summary>The map reading behind the edge labels (EdgeMode.Terrain); null otherwise.</summary>
            public EdgeLabels.Reading edgeReading;

            public void Count(string what) => placed[what] = placed.TryGetValue(what, out int n) ? n + 1 : 1;
        }

        /// <summary>Rooms larger than this stay unroofed (yards and courtyards).</summary>
        const int MaxRoofedRoom = RoomPlanner.MaxRoom;

        /// <summary>Room types with their own floor; the others get the faction's basic floor.</summary>
        static readonly Dictionary<string, string> RoomFloors = new Dictionary<string, string>
        {
            { "hospital", "SterileTile" },
            { "lab", "SterileTile" },
        };

        /// <param name="rect">the square to build on: its minimum corner is the window's origin and the layout fills
        /// model.Size cells from there</param>
        public static Result Generate(Map map, CellRect rect, Faction faction, LayoutModel model, GenerateOptions options, int seed)
        {
            int w = model.Size;
            IntVec3 origin = new IntVec3(rect.minX, 0, rect.minZ);
            rect = new CellRect(rect.minX, rect.minZ, w, w);
            var result = new Result();

            var blocked = new bool[w * w];
            var rock = new bool[w * w];
            var water = new bool[w * w];
            // condition models only: v1 models would wall water in like a rock shell
            bool waterAsRock = model.HasCondition && HeavyBridge != null;
            for (int z = 0; z < w; z++)
                for (int x = 0; x < w; x++)
                {
                    IntVec3 c = origin + new IntVec3(x, 0, z);
                    int i = z * w + x;
                    rock[i] = c.InBounds(map) && IsNaturalRock(c, map);
                    water[i] = waterAsRock && c.InBounds(map) && !rock[i] && Bridgeable(c, map);
                    blocked[i] = !c.InBounds(map) || (!rock[i] && !water[i] && IsObstacle(c, map));
                    if (rect.Contains(c))
                    {
                        if (water[i])
                            result.water++;
                        else if (rock[i])
                            result.rock++;
                        else if (blocked[i])
                            result.obstacles++;
                    }
                }
            if (model.HasEdge && options.edgeLabels == null)
                options.edgeLabels = EdgeFor(map, rect, w, options.edge, out result.edgeReading);
            var cats = new Categories(model.meta);
            if (options.furnitureModel && !options.raw)
                result.furnitureModel = DiffusionMapsMod.Furniture;
            result.waterCells = water;
            // water is rock to the model: something to build around, which it may build into as far as the dig depth
            var rockOrWater = rock.Select((r, i) => r || water[i]).ToArray();
            result.layout = LayoutGenerator.Generate(model, cats, options, new Random(seed), blocked, rockOrWater);
            result.rect = rect;

            ClearRect(map, result.rect);
            Place(map, result, faction, cats, seed);
            return result;
        }

        /// <summary>The edge labels for mode (null for EdgeMode.None); reading is set for EdgeMode.Terrain.</summary>
        public static int[] EdgeFor(Map map, CellRect rect, int w, EdgeMode mode, out EdgeLabels.Reading reading)
        {
            reading = null;
            switch (mode)
            {
                case EdgeMode.Terrain:
                    reading = EdgeLabels.FromMap(map, rect, w);
                    return reading.labels;
                case EdgeMode.AllExposed: return LayoutModel.UniformEdge(LayoutModel.EdgeExposed);
                case EdgeMode.AllUnknown: return LayoutModel.UniformEdge(LayoutModel.EdgeUnknown);
                case EdgeMode.AllBlocked: return LayoutModel.UniformEdge(LayoutModel.EdgeBlocked);
                default: return null;
            }
        }

        internal static bool IsNaturalRock(IntVec3 c, Map map) => NaturalRockAt(c, map) != null;

        static Thing NaturalRockAt(IntVec3 c, Map map)
        {
            foreach (Thing t in c.GetThingList(map))
                if (t.def.building != null && t.def.building.isNaturalRock)
                    return t;
            return null;
        }

        static TerrainDef heavyBridge;
        static bool heavyBridgeLooked;

        static TerrainDef HeavyBridge
        {
            get
            {
                if (!heavyBridgeLooked)
                {
                    heavyBridge = DefDatabase<TerrainDef>.GetNamedSilentFail("HeavyBridge");
                    heavyBridgeLooked = true;
                }
                return heavyBridge;
            }
        }

        /// <summary>Water or soft ground (no Heavy affordance) a heavy bridge can go on, not under a mountain roof.</summary>
        static bool Bridgeable(IntVec3 c, Map map)
        {
            if (map.roofGrid.RoofAt(c) is RoofDef roof && roof.isNatural)
                return false;
            TerrainDef t = c.GetTerrain(map);
            return !t.affordances.Contains(TerrainAffordanceDefOf.Heavy) && !t.IsFloor
                && map.terrainGrid.FoundationAt(c) == null && t.affordances.Contains(HeavyBridge.terrainAffordanceNeeded);
        }

        /// <summary>Other cells the layout must leave empty: open ground under a mountain roof (caves), and terrain that
        /// can't take walls (water, marsh).</summary>
        static bool IsObstacle(IntVec3 c, Map map)
        {
            if (map.roofGrid.RoofAt(c) is RoofDef roof && roof.isNatural)
                return true;
            return !c.GetTerrain(map).affordances.Contains(TerrainAffordanceDefOf.Heavy);
        }

        /// <summary>
        /// Removes plants, items, chunks and buildings in rect. Pawns and natural rock stay. In real map generation
        /// plants come after the settlement, so the compare tool clears the vanilla side the same way.
        /// </summary>
        public static void ClearRect(Map map, CellRect rect)
        {
            var toDestroy = new List<Thing>();
            foreach (IntVec3 c in rect)
                foreach (Thing t in c.GetThingList(map))
                    if (!(t is Pawn) && t.def.destroyable && !(t.def.building != null && t.def.building.isNaturalRock))
                        toDestroy.Add(t);
            foreach (Thing t in toDestroy)
                if (!t.Destroyed)
                    t.Destroy();
        }

        static void Place(Map map, Result result, Faction faction, Categories cats, int seed)
        {
            int n = result.layout.size;
            int[] grid = result.layout.grid;
            ThingDef wallStuff = BaseGenUtility.RandomCheapWallStuff(faction);
            TerrainDef floor = BaseGenUtility.RandomBasicFloorDef(faction);
            ThingDef fence = DefDatabase<ThingDef>.GetNamedSilentFail("Fence");
            ThingDef vent = DefDatabase<ThingDef>.GetNamedSilentFail("Vent");
            // cover (the model's, and loose walls that repair turned into cover): barricades before the industrial era
            ThingDef sandbags = (faction == null || faction.def.techLevel < TechLevel.Industrial
                    ? DefDatabase<ThingDef>.GetNamedSilentFail("Barricade") : null)
                ?? DefDatabase<ThingDef>.GetNamedSilentFail("Sandbags");
            ThingDef trap = DefDatabase<ThingDef>.GetNamedSilentFail("TrapSpike");
            ThingDef turret = DefDatabase<ThingDef>.GetNamedSilentFail("Turret_MiniTurret");
            var roomFloors = new Dictionary<int, TerrainDef>();

            for (int z = 0; z < n; z++)
                for (int x = 0; x < n; x++)
                {
                    IntVec3 c = new IntVec3(result.rect.minX + x, 0, result.rect.minZ + z);
                    int v = grid[z * n + x];
                    if (v != cats.empty && v != Categories.Rock)
                    {
                        if (result.waterCells != null && result.waterCells[z * n + x])
                        {
                            map.terrainGrid.SetFoundation(c, HeavyBridge);
                            result.Count("HeavyBridge");
                        }
                        else
                            MineRock(c, map, result);
                    }
                    if (v == cats.wall || v == cats.embrasure)
                        // no embrasure building in the base game; a wall keeps the line closed
                        Spawn(ThingDefOf.Wall, wallStuff, c, map, faction, result);
                    else if (v == cats.door)
                        Spawn(ThingDefOf.Door, wallStuff, c, map, faction, result);
                    else if (v == cats.fence)
                        Spawn(fence, wallStuff, c, map, faction, result);
                    else if (v == cats.mounted)
                        // the category covers vents, coolers, heaters and windows; a vent stands in for all of them
                        Spawn(vent, wallStuff, c, map, faction, result);
                    else if (v == cats.floor || v == cats.bridge)
                        // bridges are ruled out while sampling unless allowed; if any come through they are laid as floor
                        SetFloor(floor, c, map, result);
                    else if (cats.RoomType(v))
                    {
                        if (!roomFloors.TryGetValue(v, out TerrainDef roomFloor))
                        {
                            roomFloor = RoomFloors.TryGetValue(cats.Name(v), out string defName)
                                ? DefDatabase<TerrainDef>.GetNamedSilentFail(defName) ?? floor : floor;
                            roomFloors[v] = roomFloor;
                        }
                        SetFloor(roomFloor, c, map, result);
                        result.Count("room " + cats.Name(v));
                    }
                    else if (v == cats.cover)
                        Spawn(sandbags, wallStuff, c, map, faction, result);
                    else if (v == cats.trap)
                        Spawn(trap, wallStuff, c, map, faction, result);
                    else if (v == cats.turret)
                        Spawn(turret, wallStuff, c, map, faction, result);
                }
            var regions = LayoutGrid.Rooms(grid, n, cats);
            RoofRooms(map, result, regions);
            if (!result.layout.isRaw)
                RoomFurnisher.Furnish(map, result, faction, cats, wallStuff, regions, MaxRoofedRoom, seed, result.furnitureModel);
        }

        internal static Thing Spawn(ThingDef def, ThingDef wallStuff, IntVec3 c, Map map, Faction faction, Result result, Rot4 rot = default)
        {
            if (def == null)
                return null;
            ThingDef stuff = null;
            if (def.MadeFromStuff)
                stuff = wallStuff.stuffProps.CanMake(def) ? wallStuff : GenStuff.DefaultStuffFor(def);
            Thing thing = ThingMaker.MakeThing(def, stuff);
            thing.SetFaction(faction);
            GenSpawn.Spawn(thing, c, map, rot);
            result.Count(def.defName);
            return thing;
        }

        /// <summary>
        /// Rock under a built or paved cell: a cell the model dug into (digDepth), or a door repair put through rock so a
        /// room has a way out.
        /// </summary>
        static void MineRock(IntVec3 c, Map map, Result result)
        {
            Thing rock = NaturalRockAt(c, map);
            if (rock == null)
                return;
            rock.Destroy();
            result.Count("mined");
        }

        static void SetFloor(TerrainDef floor, IntVec3 c, Map map, Result result)
        {
            // with a bridge under the cell its affordances count
            if (!c.GetAffordances(map).Contains(floor.terrainAffordanceNeeded))
                return;
            map.terrainGrid.SetTerrain(c, floor);
            result.Count(floor.defName);
        }

        /// <summary>Constructed roof over enclosed rooms up to MaxRoofedRoom cells.</summary>
        static void RoofRooms(Map map, Result result, LayoutGrid.Regions regions)
        {
            int n = result.layout.size;
            int[] grid = result.layout.grid;
            for (int i = 0; i < grid.Length; i++)
            {
                if (!regions.Enclosed(i) || regions.area[regions.label[i]] > MaxRoofedRoom)
                    continue;
                IntVec3 c = new IntVec3(result.rect.minX + i % n, 0, result.rect.minZ + i / n);
                if (map.roofGrid.RoofAt(c) == null)
                {
                    map.roofGrid.SetRoof(c, RoofDefOf.RoofConstructed);
                    result.Count("roof");
                }
            }
        }

        /// <summary>
        /// Reads what is built in rect back into categories (for vanilla's side of the comparison): doors, fences, walls
        /// (anything impassable that fills its cell, natural rock excepted), and constructed floor.
        /// </summary>
        public static int[] ReadBack(Map map, CellRect rect, Categories cats)
        {
            var grid = new int[rect.Width * rect.Height];
            int i = 0;
            for (int z = rect.minZ; z <= rect.maxZ; z++)
                for (int x = rect.minX; x <= rect.maxX; x++, i++)
                {
                    var c = new IntVec3(x, 0, z);
                    Building edifice = c.GetEdifice(map);
                    ThingDef def = edifice?.def;
                    if (def != null && def.building != null && !def.building.isNaturalRock)
                    {
                        if (def.IsDoor)
                        {
                            grid[i] = cats.door;
                            continue;
                        }
                        if (def.IsFence)
                        {
                            grid[i] = cats.fence;
                            continue;
                        }
                        if (def.IsWall || (def.passability == Traversability.Impassable && def.fillPercent >= 0.99f))
                        {
                            grid[i] = cats.wall;
                            continue;
                        }
                    }
                    TerrainDef terrain = c.GetTerrain(map);
                    grid[i] = map.terrainGrid.CanRemoveTopLayerAt(c) || terrain.bridge ? cats.floor : cats.empty;
                }
            return grid;
        }
    }
}
