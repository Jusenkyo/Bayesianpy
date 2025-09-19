import numpy as np

# SIMULACIÓN MANUAL DEL TEOREMA DE BAYES
# ¡Sin necesidad de bibliotecas complejas!

print("=== TEOREMA DE BAYES SUPER SIMPLE ===")

# PRIOR: Creencia inicial (Beta(1,1) = uniforme)
alpha = 1
beta = 1
print(f"Prior: Beta({alpha}, {beta})")

# DATOS que observamos
datos = [1, 0, 1, 1, 0]  # 3 éxitos, 2 fracasos

# ACTUALIZACIÓN BAYESIANA MANUAL
for i, dato in enumerate(datos):
    if dato == 1:  # éxito
        alpha += 1
    else:  # fracaso
        beta += 1
    
    probabilidad = alpha / (alpha + beta)
    print(f"Después del dato {i+1} ({dato}): Beta({alpha}, {beta}) = {probabilidad:.3f}")

print(f"\nResultado final: Probabilidad = {probabilidad:.3f}")
