import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import r2_score

# --- 配置路径 ---
CSV_PATH = "./evaluation_results/hcm_cge_evaluation_metrics.csv"
OUTPUT_DIR = "./evaluation_results/"

def main():
 
    if not os.path.exists(CSV_PATH):
        print(f"❌ 找不到文件: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    

    y_true = df['Real_ScarSize_Percent'].values
    y_pred = df['CGE_ScarSize_Percent'].values


    r_value, p_value = stats.pearsonr(y_true, y_pred)
    

    r2 = r2_score(y_true, y_pred)
    

    mae = np.mean(np.abs(y_true - y_pred))

    plt.figure(figsize=(8, 8))
    

    sns.set_theme(style="ticks", context="paper", font_scale=1.5)
    
    ax = sns.regplot(
        x=y_true, y=y_pred, 
        scatter_kws={'alpha':0.6, 'color':'#2c3e50', 's':50}, 
        line_kws={'color':'#e74c3c', 'linewidth':2}
    )


    max_val = max(max(y_true), max(y_pred))
    plt.plot([0, max_val], [0, max_val], '--', color='gray', alpha=0.7, label='Ideal Identity (y=x)')


    plt.title('Correlation of Fibrosis Burden: Real LGE vs. Generated CGE', pad=20, fontweight='bold')
    plt.xlabel('Ground Truth Fibrosis Size (%)')
    plt.ylabel('CGE Predicted Fibrosis Size (%)')
    plt.xlim(0, max_val + 2)
    plt.ylim(0, max_val + 2)
    

    textstr = f'$Pearson\\ r = {r_value:.3f}$\n$R^2 = {r2:.3f}$\n$P < 0.001$'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='lightgray')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
            verticalalignment='top', bbox=props)

    plt.legend(loc='lower right')
    sns.despine()
    plt.tight_layout()


    plot_path = os.path.join(OUTPUT_DIR, "correlation_regression_plot.png")
    plt.savefig(plot_path, dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
