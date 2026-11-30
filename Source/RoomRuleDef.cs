using System;
using System.Collections.Generic;
using System.Linq;
using RimWorld;
using Verse;

namespace DiffusionMaps
{
    // The XML side of the settlement brief (Source/SettlementBrief.cs): which rooms a base needs, and when. Rules live in
    // 1.6/Defs/SettlementRooms.xml; other mods (or the user) add Defs or patch these with PatchOperations.

    /// <summary>One kind of room a base may need.</summary>
    public class RoomRuleDef : Def
    {
        /// <summary>The layout model's room type for it (a category of model_meta.json: bedroom, barracks, kitchen...).</summary>
        public string category;
        /// <summary>
        /// One sequence for all rules, whatever their category: lowest applied first, equal order by defName. Matters for
        /// rules with pawns (sleeping): each claims pawns later rules can no longer take, so a rule for particular pawns
        /// goes below the one with Pawns_Rest. Without pawns it only orders the brief's room list. Not a priority for
        /// dropping rooms (required).
        /// </summary>
        public int order = 100;
        /// <summary>All must hold.</summary>
        public List<BriefCondition> conditions = new List<BriefCondition>();
        /// <summary>Required rooms come before optional ones when a layout has too few.</summary>
        public bool required = true;

        // ---- sleeping rooms: set pawns, the rooms follow from how many it claims
        /// <summary>Who sleeps here; null for a room nobody is assigned to.</summary>
        public PawnSelector pawns;
        public int bedsPerRoom = 1;

        // ---- other rooms: how many
        public int count = 1;
        /// <summary>Above 0: one more room for every this many pawns beyond the first lot.</summary>
        public int pawnsPerExtraRoom;
        public int maxCount = 99;

        // ---- size in cells: minCells + cellsPerPawn * pawns served (all pawns, or the room's sleepers), at most maxCells
        public int minCells = 9;
        public float cellsPerPawn;
        public int maxCells = 150;

        /// <summary>Furniture the room must hold, as def name and count or range: &lt;Brazier&gt;1~4&lt;/Brazier&gt;.</summary>
        public List<ThingDefCountRangeClass> things = new List<ThingDefCountRangeClass>();
        /// <summary>Also the buildings the faction's ideology asks for (altars, ritual seats...).</summary>
        public bool ideoBuildings;

        public override IEnumerable<string> ConfigErrors()
        {
            foreach (string e in base.ConfigErrors())
                yield return e;
            if (category.NullOrEmpty())
                yield return "no category";
            if (bedsPerRoom < 1)
                yield return "bedsPerRoom below 1";
        }
    }

    /// <summary>Yes/no facts about the brief that aren't rooms, each true when all its conditions hold.</summary>
    public class BriefSettingsDef : Def
    {
        public List<BriefCondition> hydroponics = new List<BriefCondition>();
        public List<BriefCondition> cooling = new List<BriefCondition>();
        public List<BriefCondition> heating = new List<BriefCondition>();
    }

    // ------------------------------------------------------------------ conditions (<li Class="DiffusionMaps.Condition_X">)

    public abstract class BriefCondition
    {
        public abstract bool Met(SettlementBrief b);
    }

    public class Condition_TechLevel : BriefCondition
    {
        public TechLevel min = TechLevel.Undefined, max = TechLevel.Archotech;
        public override bool Met(SettlementBrief b) => b.techLevel >= min && b.techLevel <= max;
    }

    /// <summary>At least minShare of the settlement's pawns (and at least one) are of the xenotype.</summary>
    public class Condition_Xenotype : BriefCondition
    {
        public string xenotype;
        public float minShare = 0.01f;
        public override bool Met(SettlementBrief b)
        {
            int n = b.pawns.Count(p => p.xenotype == xenotype);
            return n > 0 && n >= minShare * b.Population;
        }
    }

    /// <summary>The faction's ideology holds any of the precepts (by def name).</summary>
    public class Condition_Precept : BriefCondition
    {
        public List<string> anyOf = new List<string>();
        public override bool Met(SettlementBrief b) =>
            b.ideo != null && b.ideo.PreceptsListForReading.Any(p => anyOf.Contains(p.def.defName));
    }

    public class Condition_Meme : BriefCondition
    {
        public List<string> anyOf = new List<string>();
        public override bool Met(SettlementBrief b) => b.ideo != null && b.ideo.memes.Any(m => anyOf.Contains(m.defName));
    }

    /// <summary>The ideology asks for at least one building.</summary>
    public class Condition_IdeoBuildings : BriefCondition
    {
        public override bool Met(SettlementBrief b) => b.IdeoBuildings.Any();
    }

    public class Condition_Faction : BriefCondition
    {
        public List<string> anyOf = new List<string>();
        public override bool Met(SettlementBrief b) => anyOf.Contains(b.faction.def.defName);
    }

    public class Condition_Population : BriefCondition
    {
        public int min, max = int.MaxValue;
        public override bool Met(SettlementBrief b) => b.Population >= min && b.Population <= max;
    }

    /// <summary>The tile's average temperature, degrees C.</summary>
    public class Condition_Temperature : BriefCondition
    {
        public float min = -999f, max = 999f;
        public override bool Met(SettlementBrief b) => b.averageTemperature >= min && b.averageTemperature <= max;
    }

    /// <summary>Days a year the tile is warm enough to grow outdoors.</summary>
    public class Condition_GrowingDays : BriefCondition
    {
        public int min, max = 60;
        public override bool Met(SettlementBrief b) => b.growingDays >= min && b.growingDays <= max;
    }

    public class Condition_Not : BriefCondition
    {
        public BriefCondition condition;
        public override bool Met(SettlementBrief b) => condition != null && !condition.Met(b);
    }

    /// <summary>At least one condition of the list holds.</summary>
    public class Condition_Any : BriefCondition
    {
        public List<BriefCondition> of = new List<BriefCondition>();
        public override bool Met(SettlementBrief b) => of.Any(c => c.Met(b));
    }

    // ------------------------------------------------------------------ who sleeps where (<pawns Class="DiffusionMaps.Pawns_X">)

    /// <summary>Picks sleepers among the pawns no earlier rule has claimed.</summary>
    public abstract class PawnSelector
    {
        public abstract IEnumerable<BriefPawn> Pick(SettlementBrief b, List<BriefPawn> unclaimed);
    }

    public class Pawns_Xenotype : PawnSelector
    {
        public string xenotype;
        public override IEnumerable<BriefPawn> Pick(SettlementBrief b, List<BriefPawn> unclaimed) =>
            unclaimed.Where(p => p.xenotype == xenotype);
    }

    /// <summary>The highest-ranking share of the population (faction leader kinds first, then by combat power, the
    /// game's nearest thing to rank among a settlement's pawn kinds).</summary>
    public class Pawns_Leading : PawnSelector
    {
        public float share = 0.15f;
        public int min = 1, max = 99;
        public override IEnumerable<BriefPawn> Pick(SettlementBrief b, List<BriefPawn> unclaimed) =>
            unclaimed.OrderByDescending(p => p.kind.factionLeader).ThenByDescending(p => p.kind.combatPower)
                .Take(Math.Max(min, Math.Min(max, GenMath.RoundRandom(share * b.Population))));
    }

    public class Pawns_Rest : PawnSelector
    {
        public override IEnumerable<BriefPawn> Pick(SettlementBrief b, List<BriefPawn> unclaimed) => unclaimed;
    }
}
