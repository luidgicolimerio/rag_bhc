# Avaliação para múltiplos valores de K usando DataFrames carregados
from irrCAC.raw import CAC
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Dicionário com os DataFrames carregados
dataframes = {
    5: df_bg3_k5,
    10: df_bg3_k10,
    25: df_bg3_k25,
    50: df_bg3_k50
}

evaluation_results_by_dataframe = {}

for k, df_results in dataframes.items():
    print(f"\n=== Avaliando com K={k} ===")
    
    # Filtrar apenas resultados válidos
    df_valid = df_results[
        (df_results['ground_truth'] != 'Unknown') & 
        (df_results['valida'] != 'Error')
    ]
    
    # Definir categorias
    categories = {
        'claim_human': df_valid[
            (df_valid['proposition_type'] == 'claim') & 
            (df_valid['author_type'] == 'human')
        ],
        'sentence_human': df_valid[
            (df_valid['proposition_type'] == 'sentence') & 
            (df_valid['author_type'] == 'human')
        ],
        'claim_llm': df_valid[
            (df_valid['proposition_type'] == 'claim') & 
            (df_valid['author_type'] == 'llm')
        ],
        'sentence_llm': df_valid[
            (df_valid['proposition_type'] == 'sentence') & 
            (df_valid['author_type'] == 'llm')
        ]
    }
    
    for cat_name, cat_data in categories.items():
        if len(cat_data) == 0:
            continue
        
        # Calcular Gwet's AC1
        if len(cat_data) > 5:
            try:
                ratings = cat_data[['ground_truth', 'valida']].rename(
                    columns={'ground_truth': 'Gold', 'valida': 'Model'}
                )
                ac1 = CAC(ratings, categories=["Supported", "Not Supported", "Not Addressed"]).gwet()
                gwets_ac1 = ac1["est"]["coefficient_value"]
                gwets_ci = ac1["est"]["confidence_interval"]
                gwets_p = ac1["est"]["p_value"]
            except:
                gwets_ac1 = 0.0
                gwets_ci = (0.0, 0.0)
                gwets_p = 1.0
        else:
            gwets_ac1 = 0.0
            gwets_ci = (0.0, 0.0)
            gwets_p = 1.0
        
        key = f"BGE_k{k}_{cat_name}"
        evaluation_results_by_dataframe[key] = {
            'gwets_ac1': gwets_ac1,
            'gwets_ci': gwets_ci,
            'gwets_p': gwets_p,
            'evaluated_propositions': len(cat_data)
        }
        
        print(f"{cat_name}: AC1={gwets_ac1:.4f}, n={len(cat_data)}")

# Gerar gráfico
x = np.array([5, 10, 25, 50])

# Extrair valores para cada categoria
y1_values = [evaluation_results_by_dataframe.get(f'BGE_k{k}_claim_human', {}).get('gwets_ac1', 0) for k in x]
y2_values = [evaluation_results_by_dataframe.get(f'BGE_k{k}_sentence_human', {}).get('gwets_ac1', 0) for k in x]
y3_values = [evaluation_results_by_dataframe.get(f'BGE_k{k}_claim_llm', {}).get('gwets_ac1', 0) for k in x]
y4_values = [evaluation_results_by_dataframe.get(f'BGE_k{k}_sentence_llm', {}).get('gwets_ac1', 0) for k in x]

y1 = np.array([int(val * 100) if isinstance(val, (int, float)) else 0 for val in y1_values])
y2 = np.array([int(val * 100) if isinstance(val, (int, float)) else 0 for val in y2_values])
y3 = np.array([int(val * 100) if isinstance(val, (int, float)) else 0 for val in y3_values])
y4 = np.array([int(val * 100) if isinstance(val, (int, float)) else 0 for val in y4_values])

plt.figure(figsize=(8, 6))
plt.plot(x, y1, color='green', linewidth=2, label='claim_human', marker='o')
plt.plot(x, y2, color='red', linewidth=2, label='sentence_human', marker='s')
plt.plot(x, y3, color='blue', linewidth=2, label='claim_llm', marker='^')
plt.plot(x, y4, color='orange', linewidth=2, label='sentence_llm', marker='d')

plt.title("Gwet's AC1 por Valor de K", fontsize=14)
plt.xlabel("Valor de K", fontsize=12)
plt.ylabel("Percent Agreement", fontsize=12)
plt.xticks(x, x)
plt.ylim(-50, 100)
plt.xlim(4, 52)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

print("\n✅ Avaliação completa para todos os valores de K!")