from bayespy.nodes import Beta
import bayespy as bp

# SOLO con Beta - MÁS SIMPLE

# Crear Beta con prior
theta = Beta([1, 1])

# Actualizar manualmente (simulando datos)
# Después de ver 1 éxito: alpha = 1 + 1 = 2, beta = 1 + 0 = 1
theta.parameters[0][0] = 2  # alpha
theta.parameters[1][0] = 1  # beta

# Forzar actualización
engine = bp.inference.VB(theta)
engine.update(repeat=1)

# Calcular probabilidad
alpha = theta.parameters[0][0]
beta = theta.parameters[1][0]
prob = alpha / (alpha + beta)

print(f"Probabilidad: {prob:.3f}")
