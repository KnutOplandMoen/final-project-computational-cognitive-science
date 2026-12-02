import jax

jax.config.update("jax_enable_x64", True)   # float64 everywhere, so ties (omega r = 1, q = b) are caught within TIE
