from bayespy.nodes import Beta
from bayespy.nodes import Bernoulli
import bayespy as bp

# EJEMPLO MUY SIMPLE CON BAYESPY

# 1. Crear el prior (nuestra creencia inicial)
theta = Beta([1, 1])  # Beta(alpha=1, beta=1)

# 2. Crear UNA sola observación
obs = Bernoulli(theta)

# 3. Observar un éxito (1)
obs.observe(1)

# 4. Hacer la inferencia (actualizar creencias)
Q = bp.inference.VB(theta, obs)
Q.update(repeat=10)

# 5. Obtener la probabilidad
prob = theta.get_moments()[0]
print(f"Probabilidad después de un éxito: {prob}")

