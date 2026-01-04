
import json
import os
import matplotlib.style
import matplotlib.pyplot as plt
import pandas as pd


_MODEL_TO_RESULTS = {
    ('openai', 'GPT-5 Mini'): "results/acf_winter_2025_openai_gpt-5-mini.json",
    ('openai', 'GPT-5.2'): "results/acf_winter_2025_openai_gpt-5.2.json",
    ('anthropic', 'Claude Haiku 4.5'): "results/acf_winter_2025_anthropic_claude-haiku-4-5.json",
    ('anthropic', 'Claude Sonnet 4.5'): "results/acf_winter_2025_anthropic_claude-sonnet-4-5.json",
    ('anthropic', 'Claude Opus 4.5'): "results/acf_winter_2025_anthropic_claude-opus-4-5.json",
    ('gemini', 'Gemini 3 Flash Preview'): "results/acf_winter_2025_gemini_gemini-3-flash-preview.json",
    ('gemini', 'Gemini 3 Pro Preview'): "results/acf_winter_2025_gemini_gemini-3-pro-preview.json",
}

if __name__ == "__main__":
    data = []
    for (provider, model_name), results_path in _MODEL_TO_RESULTS.items():
        with open(results_path, "r") as f:
            res_json = json.load(f)
        
        summary = res_json["results_summary"]
        accuracy = summary["correct"] / summary["total"]
        avg_fraction_revealed = summary["avg_fraction_revealed"]
        avg_num_tool_calls = summary["avg_calls"]
        avg_words = summary["avg_words"]
        avg_words_per_call = avg_words / avg_num_tool_calls if avg_num_tool_calls > 0 else 0
        avg_score = 5 * avg_num_tool_calls + avg_words
        
        data.append({
            "provider": provider,
            "model": model_name,
            "Accuracy": accuracy,
            "Avg Fraction Revealed": avg_fraction_revealed,
            "Avg Num Tool Calls": avg_num_tool_calls,
            "Avg Words": avg_words,
            "Avg Words Per Call": avg_words_per_call,
            "Avg Score": avg_score
        })
        print(f"{model_name} ({provider}): {accuracy:.2%} | {avg_fraction_revealed:.2%} | {avg_num_tool_calls:.2f} | {avg_words:.2f} | {avg_words_per_call:.2f} | {avg_score:.2f}")

    df = pd.DataFrame(data)
    
    # Define colors for providers
    provider_colors = {
        'openai': '#10a37f',      # OpenAI Green
        'anthropic': '#d97757',   # Anthropic Coral
        'gemini': '#1a73e8',      # Google Blue
    }
    df['color'] = df['provider'].map(provider_colors).fillna('gray')

    metrics = [
        "Accuracy", 
        "Avg Fraction Revealed", 
        "Avg Num Tool Calls", 
        "Avg Words", 
        "Avg Words Per Call", 
        "Avg Score"
    ]
    
    os.makedirs("results/plots", exist_ok=True)
    
    matplotlib.style.use('ggplot')
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        bars = plt.bar(df['model'], df[metric], color=df['color'])
        plt.title(f"{metric} by Model", fontsize=14)
        plt.ylabel(metric, fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        # Add labels on top of bars
        for bar in bars:
            height = bar.get_height()
            label = f'{height:.2f}'
            if "Accuracy" in metric or "Revealed" in metric:
                label = f'{height:.1%}'
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    label, ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        filename = metric.lower().replace(" ", "_") + ".png"
        path = os.path.join("results/plots", filename)
        plt.savefig(path)
        print(f"Saved plot to {path}")
        plt.close()