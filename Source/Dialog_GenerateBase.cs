using System;
using System.Collections.Generic;
using System.Linq;
using LudeonTK;
using RimWorld;
using UnityEngine;
using Verse;

namespace DiffusionMaps
{
    /// <summary>The dev tool's choices (Dialog_GenerateBase); kept for the session, read again at every click.</summary>
    public class GenerateChoices
    {
        public static readonly GenerateChoices Current = new GenerateChoices();

        public Faction faction;
        /// <summary>0-2: ColonistChoices; 3: the model's room types (no plan); 4: raw model output; 5: the faction's
        /// settlement brief.</summary>
        public int plan = BriefPlan;
        public const int BriefPlan = 5;
        public static readonly int[] ColonistChoices = { 3, 6, 10 };
        /// <summary>Quality bucket (best = K-1); null = unknown.</summary>
        public int? quality = 3;
        /// <summary>Four squares, qualities best to worst (3 2 / 1 0), same seed.</summary>
        public bool sweep;
        public EdgeMode edge = EdgeMode.Terrain;
        /// <summary>
        /// Density bucket; null = unknown. Default 4: about 11 rooms (v3) and 244 wall-like cells per 36x36 (vanilla about
        /// 7 and 155).
        /// </summary>
        public int? density = 4;
        public int whole = 1;
        public float doorBias = GenerateOptions.DefaultDoorBias;
        public int digDepth = 3;
        /// <summary>Dig models (v8): GenerateOptions.digBias.</summary>
        public float digBias = GenerateOptions.DefaultDigBias;
        public bool furnitureModel = true;
        /// <summary>Vanilla's settlement beside ours (not with a sweep).</summary>
        public bool compare;
        /// <summary>v1 models only (GenerateOptions.rockShell).</summary>
        public bool rockShell = true;

        public GenerateOptions Options() => new GenerateOptions
        {
            colonists = plan < ColonistChoices.Length ? ColonistChoices[plan] : (int?)null,
            raw = plan == 4,
            rockShell = rockShell,
            digDepth = digDepth,
            digBias = digBias,
            density = density,
            furnitureModel = furnitureModel,
            quality = quality,
            whole = whole,
            edge = edge,
            doorBias = doorBias,
        };

        public static IEnumerable<Faction> Factions() => Find.FactionManager.AllFactionsListForReading.Where(f =>
            !f.IsPlayer && !f.def.hidden && f.def.humanlikeFaction && !f.temporary);
    }

    /// <summary>
    /// The "Generate base..." dev tool: one row per choice (faction, room plan, and each input the installed model takes),
    /// then "Place" turns the mouse into a map tool that builds a base at every click with the choices as set. The window
    /// can be opened again to change them between clicks.
    /// </summary>
    public class Dialog_GenerateBase : Window
    {
        const float LabelWidth = 170f, RowHeight = 28f;

        public override Vector2 InitialSize => new Vector2(760f, 600f);

        public Dialog_GenerateBase()
        {
            doCloseX = true;
            draggable = true;
            closeOnClickedOutside = false;
            absorbInputAroundWindow = false;
            preventCameraMotion = false;
        }

        public override void PostClose()
        {
            base.PostClose();
            DiffusionMapsMod.Instance.WriteSettings();
        }

        public override void DoWindowContents(Rect inRect)
        {
            GenerateChoices c = GenerateChoices.Current;
            if (c.faction == null)
                c.faction = GenerateChoices.Factions().FirstOrDefault();
            LayoutModel m;
            try
            {
                m = DiffusionMapsMod.Model;
            }
            catch (Exception e)
            {
                Widgets.Label(inRect, $"The model failed to load: {e.Message}");
                return;
            }

            var l = new Listing_Standard();
            l.Begin(inRect);
            Text.Font = GameFont.Medium;
            l.Label("Generate base");
            Text.Font = GameFont.Small;
            var inputs = new List<string>();
            if (m.HasQuality) inputs.Add("quality");
            if (m.HasEdge) inputs.Add($"edges ({m.meta.edgeBand} deep)");
            if (m.HasDensity) inputs.Add("density");
            if (m.HasWhole) inputs.Add("whole base");
            if (m.HasCondition) inputs.Add(m.Dig ? "rock and water (digs)" : "rock and obstacles");
            if (m.HasRooms) inputs.Add("rooms per type");
            if (m.HasKnown) inputs.Add("terrain known");
            l.Label($"Model {DiffusionMapsMod.ModelName}, {m.Size}x{m.Size}, epoch {m.meta.epoch}; inputs: {string.Join(", ", inputs)}.");
            l.Gap(6f);

            Rect row = l.GetRect(RowHeight);
            Widgets.Label(row.LeftPartPixels(LabelWidth), "Faction");
            var fRect = new Rect(row.x + LabelWidth, row.y, row.width - LabelWidth, row.height);
            if (Widgets.ButtonText(fRect, c.faction == null ? "(none)" : $"{c.faction.Name} ({c.faction.def.label}, {c.faction.def.techLevel})"))
                Find.WindowStack.Add(new FloatMenu(GenerateChoices.Factions().Select(f =>
                    new FloatMenuOption($"{f.Name} ({f.def.label}, {f.def.techLevel})", () => c.faction = f)).ToList()));
            l.Gap(4f);

            Row(l, "Room plan", "The faction's settlement brief on this map's tile (1.6/Defs/SettlementRooms.xml), rooms typed for a colonist count, " +
                "the model's own room types, or the model's output untouched.",
                new[] { ("settlement brief", GenerateChoices.BriefPlan), ("3 colonists", 0), ("6 colonists", 1), ("10 colonists", 2), ("model's rooms", 3), ("raw output", 4) },
                c.plan, v => c.plan = v);
            if (m.HasQuality)
            {
                int k = m.meta.qualityBuckets;
                var q = Enumerable.Range(0, k).Select(b => k - 1 - b).Select(b => (b == k - 1 ? $"{b} best" : b == 0 ? "0 worst" : b.ToString(), (int?)b)).ToList();
                q.Add(("unknown", null));
                Row(l, "Quality", "Window quality bucket in training: walled area 1.0 and installed wealth 0.8, ranked into quartiles.",
                    q.ToArray(), c.quality, v => c.quality = v);
                Row(l, "Quality sweep", "Four squares, same seed and edges read the same way, best to worst: 3 2 / 1 0. Overrides quality.",
                    new[] { ("off", false), ("2x2 sweep", true) }, c.sweep, v => c.sweep = v);
            }
            if (m.HasEdge)
                Row(l, "Edges", "What lies beyond each quarter of each side. From terrain: rock or unbuildable ground (water, marsh) = blocked, buildings = base, else exposed.",
                    new[] { ("from terrain", EdgeMode.Terrain), ("all exposed", EdgeMode.AllExposed), ("all unknown", EdgeMode.AllUnknown),
                        ("all blocked", EdgeMode.AllBlocked), ("none", EdgeMode.None) },
                    c.edge, v => c.edge = v);
            if (m.HasDensity)
            {
                int k = m.meta.densityBuckets;
                var d = new List<(string, int?)> { ("unknown", null) };
                d.AddRange(Enumerable.Range(0, k).Select(b => (b == 0 ? "0 sparse" : b == k - 1 ? $"{b} dense" : b.ToString(), (int?)b)));
                Row(l, "Density", "Structure share bucket.", d.ToArray(), c.density, v => c.density = v);
            }
            if (m.HasWhole)
                Row(l, "Whole base", "Whether the window holds a whole base or a slice of a bigger one.",
                    new[] { ("whole base", 1), ("slice", 0), ("unknown", 2) }, c.whole, v => c.whole = v);
            if (m.Dig)
                Slider(l, "Dig bias", "How the base treats mountains and water. Negative: carve into the mountain and bridge " +
                    "out over water. Positive: hug the mountain and keep to dry land, building around it. 0 is the model as " +
                    $"trained; {GenerateOptions.DefaultDigBias:0.0} (default) matches how much real bases dig and bridge.",
                    c.digBias, -3f, 3f, 0.25f, v => c.digBias = v, GenerateOptions.DefaultDigBias);
            else if (m.HasCondition)
                Row(l, "Dig depth", "Rock this close to open ground is left to the model; where it builds, the rock is mined.",
                    new[] { ("0", 0), ("3", 3), ("5", 5) }, c.digDepth, v => c.digDepth = v);
            else
                Row(l, "Rock shell", "v1 models: rock given to the model as a wall shell.", new[] { ("on", true), ("off", false) },
                    c.rockShell, v => c.rockShell = v);
            Row(l, "Door bias", "Added to the model's door logit. Measured for v6: -0.25 matches real bases' door counts; lower gives fewer doors.",
                new[] { ("+0.5", 0.5f), ("0", 0f), ("-0.25", -0.25f), ("-0.5", -0.5f), ("-1", -1f), ("-1.5", -1.5f) }, c.doorBias, v => c.doorBias = v);
            Row(l, "Furniture model", "Furnish rooms with the furniture model before the rules (when installed).",
                new[] { ("on", true), ("off", false) }, c.furnitureModel, v => c.furnitureModel = v);
            Row(l, "Vanilla beside it", "Build vanilla's settlement to the left of ours (not with a quality sweep).",
                new[] { ("off", false), ("on", true) }, c.compare, v => c.compare = v);
            l.Gap(6f);
            if (m.HasEdge)
                l.CheckboxLabeled("Display edge values (mod setting)", ref DiffusionMapsMod.Settings.displayEdges,
                    "A ring of walls 3 cells outside each square, painted with the edge label given there: blue base, green exposed, " +
                    "white unknown, red blocked.");
            l.Gap(10f);
            if (l.ButtonText("Place: click on the map (right-click stops)"))
            {
                Close();
                DebugTools.curTool = new DebugTool("Generate base (right-click stops)",
                    () => DebugActions.OnClick(UI.MouseCell(), GenerateChoices.Current));
            }
            l.End();
        }

        /// <summary>A labelled slider snapped to step, with "carve" and "hug" ends and a reset button.</summary>
        static void Slider(Listing_Standard l, string label, string tip, float current, float min, float max, float step,
            Action<float> set, float reset)
        {
            Rect row = l.GetRect(RowHeight);
            Rect labelRect = row.LeftPartPixels(LabelWidth);
            Widgets.Label(labelRect, $"{label}: {current:+0.00;-0.00;0}");
            TooltipHandler.TipRegion(labelRect, tip);
            const float resetWidth = 70f;
            var slider = new Rect(row.x + LabelWidth, row.y + 6f, row.width - LabelWidth - resetWidth - 8f, row.height - 6f);
            float v = Widgets.HorizontalSlider(slider, current, min, max, false, null, "carve into it", "hug the mountain", step);
            TooltipHandler.TipRegion(slider, tip);
            if (Math.Abs(v - current) > 1e-4f)
                set(v);
            if (Widgets.ButtonText(new Rect(slider.xMax + 8f, row.y, resetWidth, row.height), "reset"))
                set(reset);
            l.Gap(4f);
        }

        static void Row<T>(Listing_Standard l, string label, string tip, (string text, T value)[] choices, T current, Action<T> set)
        {
            Rect row = l.GetRect(RowHeight);
            Rect labelRect = row.LeftPartPixels(LabelWidth);
            Widgets.Label(labelRect, label);
            TooltipHandler.TipRegion(labelRect, tip);
            float w = (row.width - LabelWidth) / choices.Length;
            for (int i = 0; i < choices.Length; i++)
            {
                var b = new Rect(row.x + LabelWidth + i * w, row.y, w - 4f, row.height);
                if (Widgets.ButtonText(b, choices[i].text))
                    set(choices[i].value);
                if (Equals(choices[i].value, current))
                    Widgets.DrawBox(b, 2);
            }
            l.Gap(4f);
        }
    }
}
