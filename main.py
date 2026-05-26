import os
import time
import importlib.util

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS  = os.path.join(BASE_DIR, "scripts")

# CONFIG
FAST_MODE = False

IMAGE_DIR = os.path.join(BASE_DIR, "datasets/candlestick_images")
FINBERT_FILE = os.path.join(BASE_DIR, "datasets/finbert_features.csv")
CNN_FILE = os.path.join(BASE_DIR, "datasets/cnn_features.csv")


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║    MULTIMODAL STOCK MARKET CRASH PREDICTION SYSTEM           ║
║    FinBERT + CNN (Candlestick) + Technical Indicators        ║
║    Attention-Based Fusion                                    ║
╚══════════════════════════════════════════════════════════════╝
"""


def exists(path):
    if os.path.isdir(path):
        return os.path.exists(path) and len(os.listdir(path)) > 0
    return os.path.exists(path)


def run_step(label, script_name):
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    t0 = time.time()

    script_path = os.path.join(SCRIPTS, script_name + ".py")
    spec = importlib.util.spec_from_file_location(script_name, script_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod.main()

    print(f"  ⏱ Completed in {time.time() - t0:.1f}s")


def main():
    print(BANNER)

    if FAST_MODE:
        print("⚡ FAST MODE ENABLED")

    # Step 1
    if not FAST_MODE:
        if exists(IMAGE_DIR):
            print(" [PIPELINE] Step 1 Completed | Candlestick Images Generated Successfully")
        else:
            run_step(
                "Step 1 - Candlestick Image Generation",
                "step1_generate_candlestick_images")

    # Step 2
    if not FAST_MODE:
        if exists(FINBERT_FILE):
            print(" [PIPELINE] Step 2 Completed | FinBERT Features Extracted Successfully")
        else:
            run_step(
                "Step 2 - FinBERT Feature Extraction",
                "step2_finbert_features")

    # Step 3
    if not FAST_MODE:
        if exists(CNN_FILE):
            print(" [PIPELINE] Step 3 Completed | CNN Features Extracted Successfully")
        else:
            run_step(
                "Step 3 - CNN Feature Extraction",
                "step3_cnn_features")

        # ALWAYS RUN
        run_step("Step 4 — Fusion Training",
                "step4_attention_fusion_train")

        run_step("Step 5 — Visualization",
                "step5_visualize_results")

        print("\n PIPELINE COMPLETE")


if __name__ == "__main__":
    main()