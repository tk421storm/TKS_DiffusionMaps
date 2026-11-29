using System;
using System.IO;
using UnityEngine;
using Verse;

namespace DiffusionMaps
{
    public class DiffusionMapsMod : Mod
    {
        public static DiffusionMapsMod Instance { get; private set; }

        /// <summary>Models/&lt;name&gt;: v5 (64x64, edge and quality inputs, set v5_64_preview); v1 to v4 still load.</summary>
        public const string ModelName = "v6_mdm";

        public static DiffusionMapsSettings Settings { get; private set; }

        public DiffusionMapsMod(ModContentPack content) : base(content)
        {
            Instance = this;
            Settings = GetSettings<DiffusionMapsSettings>();
        }

        public override string SettingsCategory() => "Diffusion Maps";

        public override void DoSettingsWindowContents(Rect inRect)
        {
            var listing = new Listing_Standard();
            listing.Begin(inRect);
            listing.CheckboxLabeled("Display edge values", ref Settings.displayEdges,
                "After each generated base, draw a ring of walls 3 cells outside its square, painted with the edge label the " +
                "model was given there: blue base, green exposed, white unknown, red blocked. Whatever is on the ring is removed.");
            listing.End();
        }

        public string ModelDir => Path.Combine(Content.RootDir, "Models", ModelName);
        public string NativeDir => Path.Combine(Content.RootDir, "Native", "win-x64");

        static LayoutModel model;

        /// <summary>
        /// The shared model, loaded on first use (about a second). Throws with a readable message if ONNX Runtime
        /// or the model files cannot be loaded.
        /// </summary>
        public static LayoutModel Model
        {
            get
            {
                if (model == null)
                    model = Instance.LoadModel(threads: 0);
                return model;
            }
        }

        /// <summary>Models/&lt;name&gt; of the furniture model (v5); optional.</summary>
        public const string FurnitureModelName = "f1_mdm";

        static FurnitureModel furniture;
        static bool furnitureTried;

        /// <summary>The furniture model, loaded on first use; null (logged once) when it is not installed or fails to load.</summary>
        public static FurnitureModel Furniture
        {
            get
            {
                if (furnitureTried)
                    return furniture;
                furnitureTried = true;
                string dir = Path.Combine(Instance.Content.RootDir, "Models", FurnitureModelName);
                if (!File.Exists(Path.Combine(dir, "model.onnx")))
                {
                    Log.Message($"[DiffusionMaps] no furniture model in {dir}; rooms get the rule furniture only");
                    return null;
                }
                try
                {
                    OnnxNative.EnsureLoaded(Instance.NativeDir);
                    furniture = new FurnitureModel(dir);
                }
                catch (Exception e)
                {
                    Log.Error($"[DiffusionMaps] furniture model failed to load: {e}");
                }
                return furniture;
            }
        }

        public LayoutModel LoadModel(int threads)
        {
            OnnxNative.EnsureLoaded(NativeDir);
            return new LayoutModel(Path.Combine(ModelDir, "model.onnx"), Path.Combine(ModelDir, "model_meta.json"), threads);
        }
    }

    public class DiffusionMapsSettings : ModSettings
    {
        /// <summary>Draw the edge labels around generated bases (EdgeDisplay).</summary>
        public bool displayEdges;

        public override void ExposeData()
        {
            Scribe_Values.Look(ref displayEdges, "displayEdges", false);
        }
    }
}
