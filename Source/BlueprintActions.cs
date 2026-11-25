using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using LudeonTK;
using RimWorld;
using RimWorld.Planet;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// Dev actions on the RealRuins blueprints in data/raw (the training data; data/ is kept out of git):
    /// - wealth and defs: market value of every blueprint's buildings, items and floors, plus a table of what the loaded
    ///   defs say about every def in the blueprints (size, bed, table, tech level, mod...)
    /// - terrain check: regenerates the source map of every blueprint captured on the current world (same seed and planet
    ///   coverage) and compares its mountains with the blueprint's roofs
    /// </summary>
    public static class BlueprintActions
    {
        const string Category = "DiffusionMaps";

        static string Root => DiffusionMapsMod.Instance.Content.RootDir;
        static string RawDir => Path.Combine(Root, "data", "raw");
        /// <summary>RealRuins' own download folder (its per-world folders, "seed-mapSize-coverage"): the terrain check reads
        /// it too, so blueprints downloaded in game for this world are compared. The training data reads data/raw only.</summary>
        static string GameDir => Path.Combine(GenFilePaths.SaveDataFolderPath, "RealRuins");

        /// <summary>Buildings that may stand on water (waterproof conduits, watermills, fishing, docks) or on bridges.</summary>
        static readonly Regex WaterOk = new Regex("Waterproof|Watermill|Fish|Dock|Pier|Bridge|WellInlet", RegexOptions.IgnoreCase);

        static string Csv(string s) => s == null ? "" : s.IndexOfAny(new[] { ',', '"', '\n', '\r' }) < 0 ? s : "\"" + s.Replace("\"", "\"\"") + "\"";
        static string F(float v) => v.ToString("0.###", CultureInfo.InvariantCulture);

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

        // ---------------------------------------------------------------- wealth

        /// <summary>What the loaded defs say about one (def, stuff) pair from the blueprints; null fields = def not loaded.</summary>
        class ThingInfo
        {
            public ThingDef def, stuff;
            public float value, beauty;
            public bool building;
            /// <summary>Humanlike sleeping slots for beds (BedUtility), else 0.</summary>
            public int bedSlots;
            /// <summary>Highest tech level among the def's research prerequisites (0 = none).</summary>
            public int researchTech;
            public int count;
            /// <summary>Def not loaded: "ignored" (hidden pipes and conduits: no value, not unknown) or "Wall" (valued as one).</summary>
            public string fallback;
        }

        /// <summary>Unloaded defs that don't change a layout: hidden or underground pipes, conduits, ducts, cables.</summary>
        static readonly Regex Infrastructure = new Regex("conduit|pipe|duct|cable|hidden|invisible|subsurface|underground", RegexOptions.IgnoreCase);

        /// <summary>Unloaded defs named as walls, minus things hung on walls; these are valued as a granite block wall.</summary>
        static readonly Regex WallLike = new Regex("^(?!.*(light|lamp|torch|sconce|shelf|mount|heater|cooler|vent|fan|screen|art|decor|banner|" +
            "painting|clock|rack|hook|planter|socket|switch|tv)).*wall", RegexOptions.IgnoreCase);

        class TerrainInfo
        {
            public TerrainDef def;
            public float value, beauty;
            public int count;
        }

        static readonly Dictionary<(string, string), ThingInfo> thingInfos = new Dictionary<(string, string), ThingInfo>();
        static readonly Dictionary<string, TerrainInfo> terrainInfos = new Dictionary<string, TerrainInfo>();

        static float Stat(BuildableDef def, StatDef stat, ThingDef stuff)
        {
            try
            {
                return def.GetStatValueAbstract(stat, stuff);
            }
            catch (Exception)
            {
                // a few modded or abstract defs throw in stat workers
                return float.NaN;
            }
        }

        static ThingInfo Thing(string defName, string stuffName)
        {
            var key = (defName, stuffName);
            if (thingInfos.TryGetValue(key, out ThingInfo info))
                return info;
            info = new ThingInfo();
            ThingDef td = DefDatabase<ThingDef>.GetNamedSilentFail(defName);
            if (td == null && defName != null)
            {
                if (Infrastructure.IsMatch(defName))
                    info.fallback = "ignored";
                else if (WallLike.IsMatch(defName))
                {
                    info.fallback = "Wall";
                    td = ThingDefOf.Wall;
                    stuffName = "BlocksGranite";
                }
            }
            if (td != null)
            {
                ThingDef sd = null;
                if (td.MadeFromStuff)
                    sd = (stuffName != null ? DefDatabase<ThingDef>.GetNamedSilentFail(stuffName) : null) ?? GenStuff.DefaultStuffFor(td);
                info.value = Stat(td, StatDefOf.MarketValue, sd);
                if (!float.IsNaN(info.value))
                {
                    info.def = td;
                    info.stuff = sd;
                    info.beauty = Stat(td, StatDefOf.Beauty, sd);
                    info.building = td.category == ThingCategory.Building;
                    if (td.IsBed && td.building != null && td.building.bed_humanlike)
                        info.bedSlots = BedUtility.GetSleepingSlotsCount(td.size);
                    if (td.researchPrerequisites != null && td.researchPrerequisites.Count > 0)
                        info.researchTech = td.researchPrerequisites.Max(r => (int)r.techLevel);
                }
            }
            thingInfos[key] = info;
            return info;
        }

        static TerrainInfo Terrain(string defName)
        {
            if (terrainInfos.TryGetValue(defName, out TerrainInfo info))
                return info;
            info = new TerrainInfo { def = DefDatabase<TerrainDef>.GetNamedSilentFail(defName) };
            if (info.def != null)
            {
                info.value = Stat(info.def, StatDefOf.MarketValue, null);
                info.beauty = Stat(info.def, StatDefOf.Beauty, null);
            }
            terrainInfos[defName] = info;
            return info;
        }

        [DebugAction(Category, "Blueprint wealth and defs (data/raw to data/blueprint_*.csv)", allowedGameStates = AllowedGameStates.Invalid)]
        static void BlueprintWealth()
        {
            LongEventHandler.QueueLongEvent(() => Run("Blueprint wealth", WealthAll), "DiffusionMaps: valuing blueprints", false, null);
        }

        /// <summary>
        /// data/blueprint_wealth.csv, one row per blueprint. Values are vanilla market values (GetStatValueAbstract, default
        /// stuff where the blueprint has none), the stat colony wealth uses, without quality or damage. Things whose def isn't
        /// loaded (other mods) are counted in unknownThings / unknownFloors, with no value, except: hidden pipes, conduits,
        /// ducts and cables go to ignoredThings (no value, not unknown), and defs named as walls are valued and counted as a
        /// granite block wall (also in fallbackWalls). rowsKept: share of rows present (truncated
        /// uploads). bedSlots: humanlike sleeping slots (a colonist count proxy). maxResearchTech / researchProjects: highest
        /// tech level and number of distinct research projects the buildings needed (a progress proxy). inGameYear: whole
        /// in-game years since the game started (5500 = first 60 days).
        /// data/blueprint_defs.csv, one row per (def, stuff) pair and floor seen: what the loaded defs say about it.
        /// </summary>
        static void WealthAll()
        {
            var watch = Stopwatch.StartNew();
            thingInfos.Clear();
            terrainInfos.Clear();
            var seen = new HashSet<string>();
            var csv = new StringBuilder("name,seed,coverage,tile,biome,mapSize,version,inGameYear,width,height,truncated,rowsKept,cells," +
                "walls,doors,buildings,items,floors,wealthBuildings,wealthItems,wealthFloors,wealth,unknownThings,unknownFloors,corpses," +
                "bedSlots,maxResearchTech,researchProjects,art,ignoredThings,fallbackWalls\n");
            var totals = new List<float>();
            var research = new HashSet<ResearchProjectDef>();
            foreach (string path in BlueprintReader.Files(RawDir))
            {
                if (!seen.Add(Path.GetFileNameWithoutExtension(path)))
                    continue;
                BlueprintHeader h = null;
                int cells = 0, walls = 0, doors = 0, buildings = 0, items = 0, floors = 0, unknownThings = 0, unknownFloors = 0, corpses = 0, maxZ = -1;
                int bedSlots = 0, maxTech = 0, art = 0, ignoredThings = 0, fallbackWalls = 0;
                float wb = 0, wi = 0, wf = 0;
                research.Clear();
                bool complete = BlueprintReader.Read(path, x => h = x, c =>
                {
                    cells++;
                    maxZ = Math.Max(maxZ, c.z);
                    if (c.terrain != null)
                    {
                        TerrainInfo ti = Terrain(c.terrain);
                        ti.count++;
                        if (ti.def != null)
                        {
                            floors++;
                            wf += ti.value;
                        }
                        else
                            unknownFloors++;
                    }
                    foreach (BlueprintThing t in c.things)
                    {
                        if (t.door) doors++;
                        else if (t.wall) walls++;
                        if (t.def == "corpse" || t.def == "Pawn")
                        {
                            corpses++;
                            continue;
                        }
                        ThingInfo info = Thing(t.def, t.stuff);
                        info.count++;
                        if (info.fallback == "ignored")
                            ignoredThings++;
                        else if (info.def == null)
                            unknownThings++;
                        else if (info.building)
                        {
                            buildings++;
                            if (info.fallback == "Wall")
                                fallbackWalls++;
                            wb += info.value;
                            bedSlots += info.bedSlots;
                            maxTech = Math.Max(maxTech, info.researchTech);
                            if (info.def.researchPrerequisites != null)
                                research.UnionWith(info.def.researchPrerequisites);
                            if (info.def.IsArt)
                                art++;
                        }
                        else
                        {
                            items++;
                            wi += info.value * t.stack;
                        }
                    }
                });
                if (h == null)
                    continue;
                float rowsKept = complete ? 1f : (maxZ + 1) / (float)Math.Max(1, h.height - 1);
                float wealth = wb + wi + wf;
                totals.Add(wealth);
                csv.Append(string.Join(",", Csv(h.name), Csv(h.seed), F(h.coverage), h.tile, Csv(h.biome), h.mapSize, Csv(h.version),
                    h.inGameYear, h.width, h.height, complete ? 0 : 1, F(rowsKept), cells, walls, doors, buildings, items, floors,
                    F(wb), F(wi), F(wf), F(wealth), unknownThings, unknownFloors, corpses,
                    bedSlots, ((TechLevel)maxTech).ToString(), research.Count, art, ignoredThings, fallbackWalls)).Append('\n');
            }
            string outPath = Path.Combine(Root, "data", "blueprint_wealth.csv");
            File.WriteAllText(outPath, csv.ToString());
            string defsPath = Path.Combine(Root, "data", "blueprint_defs.csv");
            File.WriteAllText(defsPath, DefTable());
            totals.Sort();
            string Q(float q) => totals.Count == 0 ? "-" : totals[(int)(q * (totals.Count - 1))].ToString("N0");
            var unknown = thingInfos.Where(kv => kv.Value.def == null && kv.Value.fallback == null).GroupBy(kv => kv.Key.Item1).Select(g => (g.Key, g.Sum(kv => kv.Value.count)))
                .Concat(terrainInfos.Where(kv => kv.Value.def == null).Select(kv => (kv.Key, kv.Value.count)))
                .OrderByDescending(u => u.Item2).ToList();
            long known = thingInfos.Values.Where(i => i.def != null && i.fallback == null).Sum(i => (long)i.count), total = thingInfos.Values.Sum(i => (long)i.count);
            long wallFallbacks = thingInfos.Values.Where(i => i.fallback == "Wall").Sum(i => (long)i.count);
            long ignored = thingInfos.Values.Where(i => i.fallback == "ignored").Sum(i => (long)i.count);
            Log.Message($"[DiffusionMaps] blueprint wealth: {totals.Count} blueprints in {watch.Elapsed.TotalSeconds:F0} s, wrote {outPath} and {defsPath}\n" +
                $"wealth quantiles 10/25/50/75/90%: {Q(.1f)} / {Q(.25f)} / {Q(.5f)} / {Q(.75f)} / {Q(.9f)}\n" +
                $"things with a loaded def: {known} of {total} ({100.0 * known / Math.Max(1, total):F1}%); valued as walls {wallFallbacks}, ignored pipes " +
                $"and conduits {ignored}; {unknown.Count} unknown defs, most common: " +
                string.Join(", ", unknown.Take(25).Select(u => $"{u.Item1} {u.Item2}")));
        }

        /// <summary>One row per (def, stuff) pair and floor seen in the blueprints.</summary>
        static string DefTable()
        {
            var sb = new StringBuilder("kind,def,stuff,count,loaded,mod,category,thingClass,designation,techLevel,sizeX,sizeZ,marketValue,beauty," +
                "bed,bedSlots,table,workTable,sittable,door,art,edifice,passability,fillPercent,holdsRoof,research,researchTech,fallback\n");
            string B(bool b) => b ? "1" : "0";
            const string blankInfo = ",,,,,,,,,,,,,,,,,,,,,,";
            foreach (var kv in thingInfos.OrderByDescending(kv => kv.Value.count))
            {
                ThingInfo i = kv.Value;
                ThingDef d = i.def;
                if (d == null)
                {
                    sb.Append($"thing,{Csv(kv.Key.Item1)},{Csv(kv.Key.Item2)},{i.count},0{blankInfo},{i.fallback}\n");
                    continue;
                }
                // a fallback row keeps the blueprint's def and stuff names; the rest describes the stand-in (Wall, granite blocks)
                sb.Append(string.Join(",", "thing", Csv(i.fallback != null ? kv.Key.Item1 : d.defName),
                    Csv(i.fallback != null ? kv.Key.Item2 : i.stuff?.defName ?? kv.Key.Item2), i.count, i.fallback != null ? 0 : 1, Csv(d.modContentPack?.Name),
                    d.category, Csv(d.thingClass?.Name), Csv(d.designationCategory?.defName), d.techLevel, d.size.x, d.size.z, F(i.value), F(i.beauty),
                    B(d.IsBed), i.bedSlots, B(d.IsTable), B(d.IsWorkTable), B(d.building?.isSittable ?? false), B(d.IsDoor), B(d.IsArt),
                    B(d.building?.isEdifice ?? false), d.passability, F(d.fillPercent), B(d.holdsRoof),
                    Csv(d.researchPrerequisites == null ? "" : string.Join(";", d.researchPrerequisites.Select(r => r.defName))),
                    ((TechLevel)i.researchTech).ToString(), i.fallback ?? "")).Append('\n');
            }
            foreach (var kv in terrainInfos.OrderByDescending(kv => kv.Value.count))
            {
                TerrainInfo i = kv.Value;
                TerrainDef d = i.def;
                sb.Append(d == null
                    ? $"terrain,{Csv(kv.Key)},,{i.count},0{blankInfo},\n"
                    : string.Join(",", "terrain", Csv(d.defName), "", i.count, 1, Csv(d.modContentPack?.Name), "", "", Csv(d.designationCategory?.defName),
                        "", 1, 1, F(i.value), F(i.beauty), "", "", "", "", "", "", "", "", d.passability, "", "",
                        Csv(d.researchPrerequisites == null ? "" : string.Join(";", d.researchPrerequisites.Select(r => r.defName))), "", "") + "\n");
            }
            return sb.ToString();
        }

        // ---------------------------------------------------------------- terrain

        /// <summary>
        /// Per-cell terrain code of a generated map, as written to data/terrain/&lt;blueprint&gt;.txt:
        /// M/m/r natural rock under thick / thin / no roof, C/c open ground under thick / thin natural roof (caves),
        /// W deep water, w shallow water, ',' ground that can't take heavy buildings (marsh, mud, ...), '.' ground,
        /// '?' outside the map.
        /// </summary>
        static char TerrainCode(Map map, IntVec3 c)
        {
            if (!c.InBounds(map))
                return '?';
            RoofDef roof = map.roofGrid.RoofAt(c);
            bool natural = roof != null && roof.isNatural, thick = roof != null && roof.isThickRoof;
            Building edifice = c.GetEdifice(map);
            if (edifice?.def.building != null && (edifice.def.building.isNaturalRock || edifice.def.building.isResourceRock))
                return thick ? 'M' : natural ? 'm' : 'r';
            TerrainDef terrain = map.terrainGrid.TerrainAt(c);
            if (terrain.IsWater)
                return terrain.passability == Traversability.Impassable ? 'W' : 'w';
            if (natural)
                return thick ? 'C' : 'c';
            return terrain.affordances != null && terrain.affordances.Contains(TerrainAffordanceDefOf.Heavy) ? '.' : ',';
        }

        /// <summary>
        /// A map that was never on screen has no draw sections or global layers yet, and MapDrawer.Dispose doesn't check
        /// for that: it throws halfway through Map.Dispose, the map stays in the game half disposed and its drawing fails
        /// every frame after. Empty sections (no meshes) let it dispose cleanly.
        /// </summary>
        static void PrepareDrawerForRemoval(Map map)
        {
            const System.Reflection.BindingFlags flags = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
            MapDrawer drawer = map.mapDrawer;
            var globalField = typeof(MapDrawer).GetField("global", flags);
            if (globalField != null && globalField.GetValue(drawer) == null)
                globalField.SetValue(drawer, new List<MapDrawLayer>());
            var sectionsField = typeof(MapDrawer).GetField("sections", flags);
            if (sectionsField == null || sectionsField.GetValue(drawer) != null)
                return;
            int sx = (map.Size.x + 16) / 17, sz = (map.Size.z + 16) / 17;
            var sections = new Section[sx, sz];
            for (int x = 0; x < sx; x++)
                for (int z = 0; z < sz; z++)
                    sections[x, z] = new Section(new IntVec3(x, 0, z), map);
            sectionsField.SetValue(drawer, sections);
        }

        static bool Mountain(char g) => g == 'M' || g == 'm' || g == 'r' || g == 'C' || g == 'c';
        static bool NaturalRoof(char g) => g == 'M' || g == 'm' || g == 'C' || g == 'c';

        /// <summary>RealRuins builds whose uploads reproduce their terrain (with Geological Landforms and Biome Transitions):
        /// 2.2.2.41710 and 2.2.2.34661 match about half the time on two worlds, the 1.6 launch build 16198 and the others
        /// almost never (docs/PLAN_v3.md, Terrain).</summary>
        static readonly HashSet<string> MatchingBuilds = new HashSet<string> { "2.2.2.41710", "2.2.2.34661" };

        /// <summary>Blueprints per batch: about 30 s each (map generation), and the game leaks memory over a run, so a
        /// batch is sized to finish in 2-3 hours; restart the game between batches.</summary>
        const int BatchSize = 300;

        [DebugAction(Category, "Terrain check: blueprints on this world", allowedGameStates = AllowedGameStates.Playing)]
        static void TerrainCheck() => TerrainCheck(false, null);

        [DebugAction(Category, "Terrain check: next batch (matching builds, not yet checked)", allowedGameStates = AllowedGameStates.Playing)]
        static void TerrainCheckBatch() => TerrainCheck(true, null);

        /// <summary>
        /// All blueprints of this world, or (batch) up to BatchSize of them in random order: only RealRuins builds that
        /// reproduce terrain, only blueprints without a grid in data/terrain yet, and only tiles whose biome matches (the
        /// others would be skipped anyway). Each run's summary goes to runs/terrain_check_[seed]_[coverage]_[time].txt.
        /// onFinished (the unattended batch, TerrainBatchAutorun) gets the number of blueprints checked, 0 when none were left.
        /// </summary>
        internal static void TerrainCheck(bool batch, Action<int> onFinished)
        {
            WorldInfo info = Find.World.info;
            List<BlueprintHeader> matches = null;
            int found = 0, notChecked = 0;
            LongEventHandler.QueueLongEvent(() => Run("Terrain check", () =>
            {
                matches = BlueprintReader.Files(RawDir).Concat(BlueprintReader.Files(GameDir)).Select(BlueprintReader.ReadHeader)
                    .Where(h => h != null && h.seed == info.seedString && Math.Abs(h.coverage - info.planetCoverage) < 0.001f)
                    .GroupBy(h => h.name).Select(g => g.First())
                    .GroupBy(h => h.tile).Select(g => g.First())
                    .ToList();
                found = matches.Count;
                if (!batch)
                    return;
                string terrainDir = Path.Combine(Root, "data", "terrain");
                SurfaceLayer surface = Find.WorldGrid.Surface;
                var builds = TerrainBatchAutorun.Builds != null ? new HashSet<string>(TerrainBatchAutorun.Builds) : MatchingBuilds;
                matches = matches.Where(h => builds.Contains(h.version)
                        && !File.Exists(Path.Combine(terrainDir, h.name + ".txt"))
                        && h.tile >= 0 && h.tile < surface.TilesCount
                        && Find.WorldGrid[new PlanetTile(h.tile, surface)].PrimaryBiome.defName == h.biome)
                    .ToList();
                notChecked = matches.Count;
                var rng = new System.Random();
                int size = TerrainBatchAutorun.BatchSize > 0 ? TerrainBatchAutorun.BatchSize : BatchSize;
                matches = matches.OrderBy(_ => rng.Next()).Take(size).ToList();
            }), "DiffusionMaps: finding blueprints on this world", false, null);
            var summary = new StringBuilder();
            LongEventHandler.QueueLongEvent(() =>
            {
                if (matches == null || matches.Count == 0)
                {
                    Log.Message($"[DiffusionMaps] terrain check: no blueprints {(batch ? "left to check " : "")}for seed \"{info.seedString}\", " +
                        $"coverage {info.planetCoverage} ({found} found in data/raw and RealRuins' folder)");
                    onFinished?.Invoke(0);
                    return;
                }
                summary.AppendLine($"[DiffusionMaps] terrain check, seed \"{info.seedString}\", coverage {info.planetCoverage}, " +
                    (batch ? $"batch of {matches.Count}: {found} blueprints found, {notChecked} from builds {string.Join(", ", TerrainBatchAutorun.Builds ?? MatchingBuilds.ToArray())}, " +
                             $"not yet checked and with a matching biome. " : $"{matches.Count} blueprints. ") +
                    "recall = blueprint roof-only cells (unmined mountain) that are mountain here; precision = natural roof here " +
                    "that the blueprint has a roof on; chance = mountain share of the rectangle here; open = blueprint cells with " +
                    "nothing on them that are mountain here; score = recall - open (a match is at least 0.6; judgeable with at " +
                    "least 30 roof-only cells and 2% mountain); water = 1 - share of water here under the blueprint's buildings and " +
                    "floors / that share on land (bridges excluded; a veto only: below 0.5 contradicts a match, tools/terrain_score.py).");
                summary.AppendLine("blueprint                              biome (blueprint / here)          size       roof-only  recall  precision  chance  walls on deep water   open  score        water");
                string file = Path.Combine(Root, "runs", $"terrain_check_{info.seedString}_{F(info.planetCoverage)}_{DateTime.Now:yyyyMMdd_HHmm}.txt");
                Directory.CreateDirectory(Path.Combine(Root, "runs"));
                int done = 0, queued = 0;
                foreach (BlueprintHeader h in matches)
                {
                    BlueprintHeader header = h;
                    int index = ++queued;
                    LongEventHandler.QueueLongEvent(() =>
                    {
                        Run("Terrain check " + header.name, () => summary.AppendLine(CheckOne(header)));
                        // written as it goes: a run stopped early (or a crash) keeps its lines
                        if (++done % 10 == 0)
                            File.WriteAllText(file, summary.ToString());
                    }, $"DiffusionMaps: regenerating map {index} of {matches.Count} for {header.name}", false, null);
                }
                LongEventHandler.QueueLongEvent(() =>
                {
                    summary.AppendLine("done");
                    File.WriteAllText(file, summary.ToString());
                    Log.Message(summary.ToString());
                    onFinished?.Invoke(matches.Count);
                }, "DiffusionMaps: terrain check summary", false, null);
            }, "DiffusionMaps: terrain check", false, null);
        }

        /// <summary>Regenerates the blueprint's map with a temporary player settlement, compares, writes the grids, removes it.</summary>
        static string CheckOne(BlueprintHeader h)
        {
            string label = $"{h.name}  {h.biome,-15} / ";
            SurfaceLayer surface = Find.WorldGrid.Surface;
            if (h.tile < 0 || h.tile >= surface.TilesCount)
                return label + "tile out of range";
            var tile = new PlanetTile(h.tile, surface);
            string here = Find.WorldGrid[tile].PrimaryBiome.defName;
            label += $"{here,-15}  {h.width}x{h.height,-4} ";
            if (here != h.biome)
                return label + "biome differs, skipped";
            if (Current.Game.FindMap(tile) != null || Find.WorldObjects.AnyWorldObjectAt(tile))
                return label + "tile occupied, skipped";

            // the blueprint: snapshot cells relative to the capture rectangle, row 0 = its minimum z
            int w = h.width, ht = h.height;
            var roof = new bool[w * ht];
            var things = new bool[w * ht];
            var wall = new bool[w * ht];
            // water test (tools/terrain_score.py): nothing but bridges goes on water, so solid cells on water here contradict
            var solid = new bool[w * ht];
            int maxZ = -1;
            bool complete = BlueprintReader.Read(h.path, null, c =>
            {
                if (c.x < 0 || c.x >= w || c.z < 0 || c.z >= ht)
                    return;
                int i = c.z * w + c.x;
                roof[i] = c.roof;
                things[i] = c.things.Count > 0 || c.terrain != null;
                wall[i] = c.things.Any(t => t.wall || t.door);
                bool wet = c.terrain != null && (c.terrain.Contains("Bridge") || c.terrain.Contains("Water") || c.terrain == "Marsh");
                solid[i] = !wet && (c.terrain != null || c.things.Any(t => !WaterOk.IsMatch(t.def ?? "")
                    && DefDatabase<ThingDef>.GetNamedSilentFail(t.def ?? "")?.category == ThingCategory.Building));
                maxZ = Math.Max(maxZ, c.z);
            });
            int rows = complete ? ht : maxZ;

            var settlement = (Settlement)WorldObjectMaker.MakeWorldObject(WorldObjectDefOf.Settlement);
            settlement.SetFaction(Faction.OfPlayer);
            settlement.Tile = tile;
            settlement.Name = "DiffusionMaps terrain check";
            Find.WorldObjects.Add(settlement);
            Map map = null;
            try
            {
                var watch = Stopwatch.StartNew();
                map = MapGenerator.GenerateMap(new IntVec3(h.mapSize, 1, h.mapSize), settlement, settlement.MapGeneratorDef, settlement.ExtraGenStepDefs);
                long ms = watch.ElapsedMilliseconds;
                var gen = new char[w * ht];
                for (int z = 0; z < ht; z++)
                    for (int x = 0; x < w; x++)
                        gen[z * w + x] = TerrainCode(map, new IntVec3(h.x + x, 0, h.z + z));

                int roofOnly = 0, hit = 0, natRoof = 0, natRoofCovered = 0, mountain = 0, cells = 0, wallsOnWater = 0, open = 0, openOnMountain = 0,
                    water = 0, solidOnWater = 0, solidOnLand = 0;
                for (int z = 0; z < rows; z++)
                    for (int x = 0; x < w; x++)
                    {
                        int i = z * w + x;
                        char g = gen[i];
                        cells++;
                        if (Mountain(g)) mountain++;
                        if (roof[i] && !things[i])
                        {
                            roofOnly++;
                            if (Mountain(g)) hit++;
                        }
                        else if (!roof[i] && !things[i])
                        {
                            open++;
                            if (Mountain(g)) openOnMountain++;
                        }
                        if (NaturalRoof(g))
                        {
                            natRoof++;
                            if (roof[i]) natRoofCovered++;
                        }
                        if (wall[i] && g == 'W') wallsOnWater++;
                        bool onWater = g == 'W' || g == 'w';
                        if (onWater) water++;
                        if (solid[i]) { if (onWater) solidOnWater++; else solidOnLand++; }
                    }

                Directory.CreateDirectory(Path.Combine(Root, "data", "terrain"));
                var grid = new StringBuilder($"# {h.name} seed={h.seed} coverage={F(h.coverage)} tile={h.tile} biome={here} x={h.x} z={h.z} " +
                    $"width={w} height={ht} mapSize={h.mapSize} rows z ascending; M/m/r rock (thick/thin/no roof), C/c cave roof, W/w water, ',' soft, '.' ground\n");
                for (int z = 0; z < ht; z++)
                    grid.Append(gen, z * w, w).Append('\n');
                File.WriteAllText(Path.Combine(Root, "data", "terrain", h.name + ".txt"), grid.ToString());

                // side by side, north up: blueprint ('#' wall or door, R roof only, o roofed things, '.' things or floor) | here
                var side = new StringBuilder();
                for (int z = ht - 1; z >= 0; z--)
                {
                    for (int x = 0; x < w; x++)
                    {
                        int i = z * w + x;
                        side.Append(z >= rows ? '~' : wall[i] ? '#' : roof[i] && !things[i] ? 'R' : roof[i] ? 'o' : things[i] ? '.' : ' ');
                    }
                    side.Append(" | ").Append(gen, z * w, w).Append('\n');
                }
                Directory.CreateDirectory(Path.Combine(Root, "data", "terrain_check"));
                File.WriteAllText(Path.Combine(Root, "data", "terrain_check", h.name + ".txt"), side.ToString());

                string Pct(int a, int b) => b == 0 ? "   -" : $"{100f * a / b,4:F0}%";
                float openShare = open == 0 ? 0f : (float)openOnMountain / open;
                bool judgeable = roofOnly >= 30 && mountain >= 0.02f * cells;
                string score = judgeable ? $"{(float)hit / roofOnly - openShare:+0.00;-0.00}{((float)hit / roofOnly - openShare >= 0.6f ? " match" : "")}" : "  -";
                // water score = 1 - (solid share of water cells) / (solid share of land cells); judgeable when chance would put 10 there
                float landRate = cells - water == 0 ? 0f : (float)solidOnLand / (cells - water);
                bool waterJudgeable = water >= 0.02f * cells && landRate * water >= 10f;
                string waterScore = waterJudgeable ? $"{1f - (float)solidOnWater / water / landRate:+0.00;-0.00}" : "  -";
                return label + $"{roofOnly,9}  {Pct(hit, roofOnly)}   {Pct(natRoofCovered, natRoof)}     {Pct(mountain, cells)}  {wallsOnWater,5}" +
                    $"               {Pct(openOnMountain, open)}  {score,-11}  {waterScore,5}   ({ms} ms{(complete ? "" : $", {rows} of {ht} rows")})";
            }
            finally
            {
                // errors here must not take the blueprint's line with them
                try
                {
                    if (map != null)
                    {
                        PrepareDrawerForRemoval(map);
                        Current.Game.DeinitAndRemoveMap(map, false);
                    }
                }
                catch (Exception e)
                {
                    Log.Warning($"[DiffusionMaps] terrain check {h.name}: removing the map failed: {e.Message}");
                }
                if (!settlement.Destroyed)
                    settlement.Destroy();
            }
        }
    }
}
