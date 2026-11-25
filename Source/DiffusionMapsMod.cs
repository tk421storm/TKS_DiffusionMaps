using System;
using System.IO;
using Verse;

namespace DiffusionMaps
{
    public class DiffusionMapsMod : Mod
    {
        public static DiffusionMapsMod Instance { get; private set; }

        /// <summary>Models/&lt;name&gt;: v3 (v2b plus hallways, trained on set v3_48); v2b_mdm and v1_mdm still load.</summary>
        public const string ModelName = "v4_mdm";

        public DiffusionMapsMod(ModContentPack content) : base(content)
        {
            Instance = this;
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
}
