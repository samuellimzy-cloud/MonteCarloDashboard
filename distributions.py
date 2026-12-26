# def generate_innovations(rng, n_stocks, distribution="normal", df=6):
#     if distribution == "normal":
#         Z = rng.standard_normal(size=(n_stocks, 1))
#         return Z
#
#     else:
#         raise ValueError ("Unsupported distribution")


class NormalDistribution:

    def generate(self, rng, n_stocks):
        # Generate standard normal innovations
        Z = rng.standard_normal(size=(n_stocks, 1))
        return Z

