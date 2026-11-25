using System;
using System.IO;
using Verse;

namespace DiffusionMaps
{
    /// <summary>
    /// Unattended terrain-check batches (tools/terrain_batches.ps1). Started with "-terrainbatch=SaveName" on the command
    /// line, the game loads that save once startup is done, runs "Terrain check: next batch" and quits when the batch is
    /// done, so the script can start the next one in a fresh process (the game leaks memory over a batch).
    /// Each run writes runs/terrain_batch_status.txt: "checked N" (N = 0: nothing left on this world) or "error ...".
    /// "-terrainbuilds=2.2.2.41846,2.2.2.36610" checks uploads from those RealRuins builds instead of the matching ones
    /// (testing whether a build reproduces terrain, docs/PLAN_v6.md step 1). "-terrainbatchsize=100" checks at most
    /// that many blueprints per run (default BlueprintActions.BatchSize, 300; smaller batches use less memory).
    /// </summary>
    [StaticConstructorOnStartup]
    public static class TerrainBatchAutorun
    {
        public static readonly string SaveName;
        /// <summary>RealRuins builds to check instead of BlueprintActions.MatchingBuilds (null: the matching ones).</summary>
        public static readonly string[] Builds;
        /// <summary>Blueprints per batch from -terrainbatchsize (0: BlueprintActions.BatchSize).</summary>
        public static readonly int BatchSize;
        static bool started;

        static string StatusFile => Path.Combine(DiffusionMapsMod.Instance.Content.RootDir, "runs", "terrain_batch_status.txt");

        static TerrainBatchAutorun()
        {
            foreach (string arg in Environment.GetCommandLineArgs())
                if (arg.StartsWith("-terrainbatch=", StringComparison.OrdinalIgnoreCase))
                    SaveName = arg.Substring("-terrainbatch=".Length).Trim('"');
                else if (arg.StartsWith("-terrainbuilds=", StringComparison.OrdinalIgnoreCase))
                    Builds = arg.Substring("-terrainbuilds=".Length).Trim('"')
                        .Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
                else if (arg.StartsWith("-terrainbatchsize=", StringComparison.OrdinalIgnoreCase))
                    int.TryParse(arg.Substring("-terrainbatchsize=".Length), out BatchSize);
            if (string.IsNullOrEmpty(SaveName))
                return;
            if (!File.Exists(GenFilePaths.FilePathForSavedGame(SaveName)))
            {
                Finish($"error: no save named \"{SaveName}\" in {GenFilePaths.SavedGamesFolderPath}");
                return;
            }
            Log.Message($"[DiffusionMaps] terrain batch: loading save \"{SaveName}\"");
            LongEventHandler.ExecuteWhenFinished(() => GameDataSaveLoader.LoadGame(SaveName));
        }

        /// <summary>Called by TerrainBatchComponent once the save is loaded.</summary>
        internal static void OnGameLoaded()
        {
            if (string.IsNullOrEmpty(SaveName) || started)
                return;
            started = true;
            try
            {
                BlueprintActions.TerrainCheck(true, n => Finish("checked " + n));
            }
            catch (Exception e)
            {
                Finish("error: " + e.Message);
            }
        }

        static void Finish(string status)
        {
            Log.Message("[DiffusionMaps] terrain batch: " + status + ", quitting");
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(StatusFile));
                File.WriteAllText(StatusFile, status + Environment.NewLine);
            }
            catch (Exception e)
            {
                Log.Error("[DiffusionMaps] could not write " + StatusFile + ": " + e);
            }
            LongEventHandler.ExecuteWhenFinished(Root.Shutdown);
        }
    }

    /// <summary>Starts the unattended terrain batch once a game is loaded (does nothing without -terrainbatch).</summary>
    public class TerrainBatchComponent : GameComponent
    {
        public TerrainBatchComponent(Game game) { }

        public override void LoadedGame() => TerrainBatchAutorun.OnGameLoaded();
    }
}
