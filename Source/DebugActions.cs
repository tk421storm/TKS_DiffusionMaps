using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using LudeonTK;
using RimWorld;
using RimWorld.BaseGen;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// Dev-mode actions for checking the model inside the game. They work from the main menu as well as in a game
    /// (allowedGameStates = Invalid means no restriction).
    /// </summary>
    public static class DebugActions
    {
        const string Category = "DiffusionMaps";

        [DebugAction(Category, "Sample layout (log)", allowedGameStates = AllowedGameStates.Invalid)]
        static void SampleLayout()
        {
            Run("Sample layout", () =>
            {
                var report = new StringBuilder();
                var watch = Stopwatch.StartNew();
                LayoutModel m = DiffusionMapsMod.Model;
                report.AppendLine($"model ready in {watch.ElapsedMilliseconds} ms (ONNX Runtime {LayoutModel.RuntimeVersion}, native {OnnxNative.LoadedPath})");
                int seed = Rand.Int;
                watch.Restart();
                int[] grid = m.Sample(new Random(seed));
                report.AppendLine($"sampled 1 layout in {watch.ElapsedMilliseconds} ms ({m.meta.sampler.steps} steps, seed {seed}, " +
                    $"condition input {(m.HasCondition ? "yes" : "no")}, density input {(m.HasDensity ? "yes" : "no")})");
                report.Append(Render(grid, m.meta));
                Log.Message(report.ToString());
            });
        }

        [DebugAction(Category, "Benchmark (all threads vs 1 thread)", allowedGameStates = AllowedGameStates.Invalid)]
        static void Benchmark()
        {
            Run("Benchmark", () =>
            {
                var report = new StringBuilder();
                Time(report, "all threads", DiffusionMapsMod.Model);
                using (LayoutModel single = DiffusionMapsMod.Instance.LoadModel(threads: 1))
                    Time(report, "1 thread", single);
                Log.Message(report.ToString());
            });
        }

        /// <summary>
        /// Deterministic sample (argmax, no noise), written as base-36 digits to runs/ingame_deterministic.txt so it can be
        /// compared with the Python reference sampler (train/ort_reference.py). Models with a condition or density input
        /// get the reference scene (LayoutModel.ReferenceScene).
        /// </summary>
        [DebugAction(Category, "Deterministic sample (write file)", allowedGameStates = AllowedGameStates.Invalid)]
        static void DeterministicSample()
        {
            Run("Deterministic sample", () =>
            {
                LayoutModel m = DiffusionMapsMod.Model;
                int[] grid = m.Sample(null, deterministic: true, cond: m.HasCondition ? LayoutModel.ReferenceScene(m.Size) : null,
                    density: m.HasDensity ? LayoutModel.ReferenceDensity : (int?)null);
                string dir = Path.Combine(DiffusionMapsMod.Instance.Content.RootDir, "runs");
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, "ingame_deterministic.txt");
                File.WriteAllText(path, Digits(grid, m.Size));
                Log.Message($"[DiffusionMaps] wrote {path}\n{Render(grid, m.meta)}");
            });
        }

        /// <summary>Vanilla's side: its SettlementSizeRange midpoint (34-38). Ours is the model's whole window (48 for v3).</summary>
        const int VanillaSize = 36;
        /// <summary>Space between the two sides.</summary>
        const int CompareGap = 12;

        /// <summary>Whether layouts give rock to the model as a shell (GenerateOptions.rockShell). On by default; v1 models only.</summary>
        static bool rockShell = true;
        /// <summary>GenerateOptions.digDepth for models with a condition input.</summary>
        static int digDepth = 3;
        /// <summary>
        /// GenerateOptions.density for models with a density input; null = unknown. Default 4: about 11 rooms (v3)
        /// and 244 wall-like cells per 36x36 (vanilla about 7 and 155; 3 gives about 5 and 158, unknown about 4 and 122).
        /// </summary>
        static int? density = 4;
        /// <summary>Colonist counts offered in the place and compare menus (GenerateOptions.colonists); "off" keeps the model's room types.</summary>
        static readonly int[] ColonistChoices = { 3, 6, 10 };

        [DebugAction(Category, "Toggle rock shell (v1 models)", allowedGameStates = AllowedGameStates.Invalid)]
        static void ToggleRockShell()
        {
            rockShell = !rockShell;
            Messages.Message($"DiffusionMaps: rock shell {(rockShell ? "on (build against mountains)" : "off (rock is empty ground)")}",
                MessageTypeDefOf.NeutralEvent, false);
        }

        /// <summary>GenerateOptions.furnitureModel: furnish rooms with the furniture model before the rules.</summary>
        static bool furnitureModel = true;

        [DebugAction(Category, "Toggle furniture model", allowedGameStates = AllowedGameStates.Invalid)]
        static void ToggleFurnitureModel()
        {
            furnitureModel = !furnitureModel;
            Messages.Message($"DiffusionMaps: furniture model {(furnitureModel ? "on (model first, rules fill the rest)" : "off (rules only)")}",
                MessageTypeDefOf.NeutralEvent, false);
        }

        [DebugAction(Category, "Cycle dig depth (0, 3, 5)", allowedGameStates = AllowedGameStates.Invalid)]
        static void CycleDigDepth()
        {
            digDepth = digDepth == 0 ? 3 : digDepth == 3 ? 5 : 0;
            Messages.Message($"DiffusionMaps: dig depth {digDepth}" + (digDepth == 0 ? " (rock stays as is)" : " (the model may mine rock this deep)"),
                MessageTypeDefOf.NeutralEvent, false);
        }

        [DebugAction(Category, "Cycle density (unknown, 0-4)", allowedGameStates = AllowedGameStates.Invalid)]
        static void CycleDensity()
        {
            density = density == null ? 0 : density < 4 ? density + 1 : null;
            Messages.Message($"DiffusionMaps: density {(density.HasValue ? density + " (0 sparse, 4 dense)" : "unknown")}",
                MessageTypeDefOf.NeutralEvent, false);
        }

        /// <summary>
        /// Pick a faction and a colonist count (the room plan), then click on the map: vanilla's settlement generator builds a
        /// 36x36 base to the left of the click, and the model builds one (its whole window, 48x48 for v3) to the right, same
        /// faction. No pawns. Both are logged with their measures. Click again for more pairs; right-click to stop.
        /// </summary>
        [DebugAction(Category, "Compare with vanilla settlement...", allowedGameStates = AllowedGameStates.PlayingOnMap)]
        static List<DebugActionNode> CompareWithVanilla() => FactionNodes(compare: true);

        /// <summary>Like the compare tool, but only builds the model's layout, centred on the click.</summary>
        [DebugAction(Category, "Place diffusion layout...", allowedGameStates = AllowedGameStates.PlayingOnMap)]
        static List<DebugActionNode> PlaceLayout() => FactionNodes(compare: false);

        /// <summary>
        /// Faction, then colonists for the room plan; each leaf is a map tool. Wall seeds are no longer offered here
        /// (GenerateOptions.seeds; LayoutCheck still tests them).
        /// </summary>
        static List<DebugActionNode> FactionNodes(bool compare)
        {
            var nodes = new List<DebugActionNode>();
            foreach (Faction faction in Find.FactionManager.AllFactionsListForReading)
            {
                if (faction.IsPlayer || faction.def.hidden || !faction.def.humanlikeFaction || faction.temporary)
                    continue;
                Faction local = faction;
                var factionNode = new DebugActionNode($"{faction.Name} ({faction.def.label}, {faction.def.techLevel})");
                foreach (int count in ColonistChoices)
                    factionNode.AddChild(Tool($"{count} colonists", local, compare, new GenerateOptions { colonists = count }));
                factionNode.AddChild(Tool("no room plan (the model's room types)", local, compare, new GenerateOptions()));
                factionNode.AddChild(Tool("raw model output (no repair, floor step, room plan or furniture)", local, compare,
                    new GenerateOptions { raw = true }));
                nodes.Add(factionNode);
            }
            return nodes;
        }

        static DebugActionNode Tool(string label, Faction faction, bool compare, GenerateOptions options) =>
            new DebugActionNode(label, DebugActionType.ToolMap) { action = () => OnClick(UI.MouseCell(), faction, compare, options) };

        /// <summary>Real time when the last layout was finished: a click within a second after (a double click) is ignored.</summary>
        static float lastBuilt = -10f;

        static void OnClick(IntVec3 click, Faction faction, bool compare, GenerateOptions options)
        {
            if (UnityEngine.Time.realtimeSinceStartup - lastBuilt < 1f)
                return;
            Run("Compare", () =>
            {
                Map map = Find.CurrentMap;
                // Buildings spawned by the last click and destroyed by this one before the map's next update would leave
                // their power connections queued for things that no longer exist (crash in PowerConnectionMaker): settle
                // the power grid first, and again after building.
                map.powerNetManager.UpdatePowerNetsAndConnections_First();
                LayoutModel model = DiffusionMapsMod.Model;
                int size = model.Size;
                var ours = compare
                    ? new CellRect(click.x + CompareGap / 2, click.z - size / 2, size, size)
                    : new CellRect(click.x - size / 2, click.z - size / 2, size, size);
                var vanilla = new CellRect(click.x - CompareGap / 2 - VanillaSize, click.z - VanillaSize / 2, VanillaSize, VanillaSize);
                CellRect inside = CellRect.WholeMap(map).ContractedBy(1);
                if (!ours.FullyContainedWithin(inside) || (compare && !vanilla.FullyContainedWithin(inside)))
                {
                    Messages.Message("Not enough room here: needs " + (compare ? $"{VanillaSize + CompareGap + size}x{size}" : $"{size}x{size}") + " cells inside the map.", MessageTypeDefOf.RejectInput, false);
                    return;
                }

                var cats = new Categories(model.meta);
                options.rockShell = rockShell;
                options.digDepth = digDepth;
                options.density = density;
                options.furnitureModel = furnitureModel;
                var report = new StringBuilder();
                report.AppendLine($"[DiffusionMaps] {faction.Name} ({faction.def.label}), {options}");
                int[] vanillaGrid = null;
                if (compare)
                {
                    var watch = Stopwatch.StartNew();
                    LayoutPlacer.ClearRect(map, vanilla);
                    GenerateVanilla(map, vanilla, faction);
                    vanillaGrid = LayoutPlacer.ReadBack(map, vanilla, cats);
                    report.AppendLine($"vanilla  {vanilla} in {watch.ElapsedMilliseconds} ms: {LayoutStats.Of(vanillaGrid, VanillaSize, cats)}");
                    MoteMaker.ThrowText(Label(vanilla), map, "vanilla", 8f);
                }

                int seed = Rand.Int;
                LayoutPlacer.Result result = LayoutPlacer.Generate(map, ours, faction, model, options, seed);
                GeneratedLayout layout = result.layout;
                string rockMode = model.HasCondition ? $"dig depth {options.digDepth}, {layout.dug} rock cells dug" : $"rock shell {(options.rockShell ? "on" : "off")}";
                report.AppendLine($"ours     {result.rect} sampled in {layout.sampleMs} ms, seed {seed}, {layout.seedsPlaced} seeds placed, {rockMode}, {result.rock} rock and {result.obstacles} other obstacle cells");
                report.AppendLine($"  model:  {layout.before}");
                report.AppendLine(options.raw ? "  repair: skipped (raw model output)" : $"  repair: {layout.repairs}");
                if (options.pathFloors && !options.raw)
                    report.AppendLine($"  floors: {layout.floorDropped} model floor cells outside rooms dropped, {layout.floorPaved} path cells paved");
                report.AppendLine($"  built:  {layout.after}");
                report.AppendLine("  placed: " + string.Join(", ", result.placed.Select(p => $"{p.Key} {p.Value}")));
                if (layout.plan != null)
                    report.AppendLine("  program: " + layout.plan);
                if (result.furnitureModel != null)
                    report.AppendLine($"  furniture model: {result.furnitureRooms} rooms sampled in {result.furnitureMs} ms");
                else if (options.furnitureModel && !options.raw)
                    report.AppendLine("  furniture model: not installed (rules only)");
                report.AppendLine("  room roles: " + RoomFurnisher.RoleReport(map, result));
                foreach (string room in result.furnitureSamples)
                    report.AppendLine("  model room " + room);
                // the two sides differ in size, so one after the other
                if (compare)
                    report.AppendLine("vanilla:").Append(LayoutGrid.Render(vanillaGrid, VanillaSize, cats)).AppendLine("ours:");
                report.Append(LayoutGrid.Render(layout.grid, layout.size, cats));
                MoteMaker.ThrowText(Label(result.rect), map, "diffusion", 8f);
                map.powerNetManager.UpdatePowerNetsAndConnections_First();
                Log.Message(report.ToString());
            });
            lastBuilt = UnityEngine.Time.realtimeSinceStartup;
        }

        static UnityEngine.Vector3 Label(CellRect rect) => new IntVec3(rect.CenterCell.x, 0, rect.maxZ + 2).ToVector3Shifted();

        /// <summary>The same call GenStep_Settlement makes, without pawns.</summary>
        static void GenerateVanilla(Map map, CellRect rect, Faction faction)
        {
            var parms = new ResolveParams
            {
                rect = rect,
                faction = faction,
                settlementDontGeneratePawns = true,
            };
            BaseGen.globalSettings.map = map;
            BaseGen.globalSettings.minBuildings = 1;
            BaseGen.globalSettings.minBarracks = 1;
            if (faction == Faction.OfEmpire)
            {
                BaseGen.globalSettings.minThroneRooms = 1;
                BaseGen.globalSettings.minLandingPads = 1;
            }
            BaseGen.symbolStack.Push("settlement", parms);
            BaseGen.Generate();
        }

        static void Time(StringBuilder report, string label, LayoutModel m)
        {
            var watch = Stopwatch.StartNew();
            m.Sample(new Random(1));   // warm-up
            long first = watch.ElapsedMilliseconds;
            const int runs = 3;
            watch.Restart();
            for (int i = 0; i < runs; i++)
                m.Sample(new Random(i + 2));
            report.AppendLine($"{label}: first sample {first} ms, then {watch.ElapsedMilliseconds / runs} ms per sample ({m.meta.sampler.steps} steps)");
        }

        static void Run(string name, Action action)
        {
            try
            {
                action();
            }
            catch (Exception e)
            {
                Log.Error($"[DiffusionMaps] {name} failed: {e}");
            }
        }

        /// <summary>ASCII picture, north at the top, with the model's category characters.</summary>
        public static string Render(int[] grid, ModelMeta meta) => LayoutGrid.Render(grid, meta.window, new Categories(meta));

        /// <summary>One line per row, row 0 (south) first, one base-36 digit per cell (as train/ort_reference.py).</summary>
        public static string Digits(int[] grid, int n)
        {
            var sb = new StringBuilder();
            for (int z = 0; z < n; z++)
            {
                for (int x = 0; x < n; x++)
                    sb.Append(LayoutModel.Base36[grid[z * n + x]]);
                sb.Append('\n');
            }
            return sb.ToString();
        }
    }
}
