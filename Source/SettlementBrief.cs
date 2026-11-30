using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using RimWorld;
using RimWorld.Planet;
using Verse;

namespace DiffusionMaps
{
    public class BriefPawn
    {
        public PawnKindDef kind;
        /// <summary>Def name; "Baseliner" without Biotech or a chosen xenotype.</summary>
        public string xenotype;
    }

    /// <summary>One room the base needs.</summary>
    public class RoomRequest
    {
        public RoomRuleDef rule;
        /// <summary>The model's room type.</summary>
        public string category;
        public int beds, cells;
        public bool required;
        public readonly List<(ThingDef def, int count)> things = new List<(ThingDef, int)>();

        public override string ToString() =>
            $"{rule.label} [{category}] {cells}+ cells" + (beds > 0 ? $", {beds} bed{(beds > 1 ? "s" : "")}" : "") +
            (things.Count > 0 ? ": " + string.Join(", ", things.Select(t => $"{t.count} {t.def.defName}")) : "") +
            (required ? "" : " (optional)");
    }

    /// <summary>What a security step after layout generation gets (not used yet).</summary>
    public class SecurityBrief
    {
        public TechLevel techLevel;
        /// <summary>The defenders' points (vanilla settlements: 1150-1600).</summary>
        public float points;
        public float lootValue;
    }

    /// <summary>
    /// What a base for a faction on a tile needs, before any layout exists: who lives there, the climate, and the rooms
    /// (from the RoomRuleDefs, 1.6/Defs/SettlementRooms.xml). The input other code gives the generator. Farms are not
    /// rooms here (a step after the layout, outside the window); hydroponics is a flag.
    /// </summary>
    public class SettlementBrief
    {
        public Faction faction;
        public Ideo ideo;
        public TechLevel techLevel;
        public PlanetTile tile;
        public readonly List<BriefPawn> pawns = new List<BriefPawn>();
        public int Population => pawns.Count;

        public float averageTemperature;
        public int growingDays;
        public string biome, hilliness;
        public bool river, road, coast;
        public bool hydroponics, cooling, heating;

        public readonly List<RoomRequest> rooms = new List<RoomRequest>();
        public SecurityBrief security;
        /// <summary>Rules that applied but claimed nothing, and the like.</summary>
        public readonly List<string> notes = new List<string>();

        public IEnumerable<ThingDef> IdeoBuildings => ideo == null ? Enumerable.Empty<ThingDef>()
            : ideo.PreceptsListForReading.OfType<Precept_Building>().Select(p => p.ThingDef).Where(d => d != null);

        /// <param name="points">defender points; null = vanilla's settlement range</param>
        public static SettlementBrief For(Faction faction, PlanetTile tile, int seed, float? points = null)
        {
            var b = new SettlementBrief { faction = faction, ideo = faction.ideos?.PrimaryIdeo, techLevel = faction.def.techLevel, tile = tile };
            Rand.PushState(seed);
            try
            {
                float p = points ?? RimWorld.BaseGen.SymbolResolver_Settlement.DefaultPawnsPoints.RandomInRange;
                b.security = new SecurityBrief { techLevel = b.techLevel, points = p, lootValue = RimWorld.BaseGen.SymbolResolver_Settlement.DefaultLootMarketValue };
                b.ReadPawns(p, seed);
                b.ReadTile();
                foreach (BriefSettingsDef s in DefDatabase<BriefSettingsDef>.AllDefsListForReading)
                {
                    b.hydroponics |= s.hydroponics.Count > 0 && s.hydroponics.All(c => c.Met(b));
                    b.cooling |= s.cooling.Count > 0 && s.cooling.All(c => c.Met(b));
                    b.heating |= s.heating.Count > 0 && s.heating.All(c => c.Met(b));
                }
                b.ApplyRules();
            }
            finally
            {
                Rand.PopState();
            }
            return b;
        }

        /// <summary>The settlement's defenders as vanilla would pick them (kinds and xenotypes, no pawns made).</summary>
        void ReadPawns(float points, int seed)
        {
            var parms = new PawnGroupMakerParms
            {
                faction = faction, tile = tile, points = points, inhabitants = true, seed = seed,
                groupKind = PawnGroupKindDefOf.Settlement,
            };
            if (!PawnGroupMakerUtility.TryGetRandomPawnGroupMaker(parms, out PawnGroupMaker maker))
            {
                notes.Add("the faction has no settlement pawn group: no pawns");
                return;
            }
            foreach (PawnGenOptionWithXenotype o in PawnGroupMakerUtility.ChoosePawnGenOptionsByPoints(points, maker.options, parms))
                pawns.Add(new BriefPawn { kind = o.Option.kind, xenotype = o.Xenotype?.defName ?? "Baseliner" });
        }

        void ReadTile()
        {
            Tile t = Find.WorldGrid[tile];
            averageTemperature = t.temperature;
            growingDays = GenTemperature.TwelfthsInAverageTemperatureRange(tile, 6f, 42f).Count * 5;
            biome = t.PrimaryBiome?.defName ?? "?";
            hilliness = t.hilliness.ToString();
            river = t is SurfaceTile s && s.Rivers != null && s.Rivers.Count > 0;
            road = t is SurfaceTile r && r.Roads != null && r.Roads.Count > 0;
            coast = t.IsCoastal;
        }

        void ApplyRules()
        {
            var unclaimed = new List<BriefPawn>(pawns);
            foreach (RoomRuleDef rule in DefDatabase<RoomRuleDef>.AllDefsListForReading.OrderBy(r => r.order).ThenBy(r => r.defName))
            {
                if (!rule.conditions.All(c => c.Met(this)))
                    continue;
                if (rule.pawns != null)
                {
                    List<BriefPawn> sleepers = rule.pawns.Pick(this, unclaimed).ToList();
                    foreach (BriefPawn p in sleepers)
                        unclaimed.Remove(p);
                    for (int left = sleepers.Count; left > 0; left -= rule.bedsPerRoom)
                    {
                        int beds = Math.Min(left, rule.bedsPerRoom);
                        Add(rule, beds, beds);
                    }
                }
                else
                {
                    int n = rule.count + (rule.pawnsPerExtraRoom > 0 ? Math.Max(0, Population - 1) / rule.pawnsPerExtraRoom : 0);
                    for (int k = 0; k < Math.Min(n, rule.maxCount); k++)
                        Add(rule, 0, Population);
                }
            }
            if (unclaimed.Count > 0)
                notes.Add($"{unclaimed.Count} pawns without a bed: no sleeping rule took them");
        }

        void Add(RoomRuleDef rule, int beds, int served)
        {
            var room = new RoomRequest
            {
                rule = rule, category = rule.category, beds = beds, required = rule.required,
                cells = Math.Min(rule.maxCells, rule.minCells + GenMath.RoundRandom(rule.cellsPerPawn * served)),
            };
            foreach (ThingDefCountRangeClass t in rule.things)
                if (t?.thingDef != null)
                {
                    // a bed-like thing given as 1 in a room of several sleepers means one each
                    int count = t.countRange.RandomInRange * (beds > 1 && t.thingDef.IsBed ? beds : 1);
                    if (count > 0)
                        room.things.Add((t.thingDef, count));
                }
            if (rule.ideoBuildings)
                foreach (ThingDef d in IdeoBuildings)
                    room.things.Add((d, 1));
            rooms.Add(room);
        }

        /// <summary>The rooms as the planner takes them (GenerateOptions.program).</summary>
        public List<ProgramRoom> Program() => rooms.Select(r =>
        {
            var room = new ProgramRoom { label = r.rule.label, category = r.category, cells = r.cells, beds = r.beds, required = r.required };
            room.things.AddRange(r.things.Select(t => (t.def.defName, t.count)));
            return room;
        }).ToList();

        /// <summary>Room types the installed model doesn't have.</summary>
        public IEnumerable<string> UnknownCategories(ICollection<string> modelCategories) =>
            rooms.Select(r => r.category).Distinct().Where(c => !modelCategories.Contains(c));

        public override string ToString()
        {
            var s = new StringBuilder();
            s.AppendLine($"{faction.Name} ({faction.def.defName}), {techLevel}" + (ideo != null ? $", ideology {ideo.name}" : ""));
            s.AppendLine($"  tile: {biome}, {hilliness}, {averageTemperature:0} C average, {growingDays} growing days" +
                (river ? ", river" : "") + (road ? ", road" : "") + (coast ? ", coast" : ""));
            s.AppendLine($"  hydroponics {(hydroponics ? "yes" : "no")}, cooling {(cooling ? "yes" : "no")}, heating {(heating ? "yes" : "no")}");
            s.AppendLine($"  {Population} pawns ({security.points:0} points): " + string.Join(", ", pawns.GroupBy(p => p.kind.defName).OrderByDescending(g => g.Count()).Select(g => $"{g.Count()} {g.Key}")));
            s.AppendLine("  xenotypes: " + string.Join(", ", pawns.GroupBy(p => p.xenotype).OrderByDescending(g => g.Count()).Select(g => $"{g.Count()} {g.Key}")));
            if (ideo != null)
                s.AppendLine("  precepts that may matter: " + string.Join(", ", ideo.PreceptsListForReading.Select(p => p.def.defName)
                    .Where(n => n.StartsWith("Slavery") || n.StartsWith("Prisoner") || n.StartsWith("Sleeping") || n.StartsWith("Corpses")))
                    + "; memes " + string.Join(", ", ideo.memes.Select(m => m.defName)));
            s.AppendLine($"  {rooms.Count} rooms, {rooms.Sum(r => r.beds)} beds, at least {rooms.Sum(r => r.cells)} cells of floor (the window has {64 * 64} with walls):");
            foreach (var g in rooms.GroupBy(r => r.ToString()))
                s.AppendLine($"    {g.Count()}x {g.Key}");
            foreach (string n in notes)
                s.AppendLine("  note: " + n);
            return s.ToString();
        }
    }
}
