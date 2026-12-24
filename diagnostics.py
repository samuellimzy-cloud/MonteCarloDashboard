import numpy as np
from scipy import stats

log_returns = np.array([-2, -1, 0, 0, 3], dtype=float)

def skew_kurt(log_returns):
    def calc_moments(log_returns):
        m1 = np.mean(log_returns)
        deviations = log_returns - m1

        m2 = np.mean(deviations ** 2) #2nd moment for var
        m3 = np.mean(deviations ** 3) #3rd moment for skew
        m4 = np.mean(deviations ** 4) #4th moment for kurtosis

        return m1, m2, m3, m4


    _, m2, m3, m4 = calc_moments(log_returns)
    n = len(log_returns)

    if n < 4:
        raise ValueError("At least 4 observations are required.")

    if m2 == 0:
        raise ValueError("Variance must be non-zero.")

    skew = m3 / (m2 ** 1.5) #Fisher-Pearson coeff of skewness
    kurtosis = m4 / (m2 ** 2)
    excess_kurt = kurtosis - 3 #Fisher excess kurtosis


    #correct for sample bias
    skew_unbiased = (np.sqrt(n*(n-1))/(n-2))*skew
    kurt_unbiased = ((n-1)/((n-2)*(n-3)))*((n+1)*excess_kurt+6)

    return skew, kurtosis, excess_kurt, skew_unbiased, kurt_unbiased

def distribution_diagnostics(log_returns):
    diagnostics = log_returns.apply(skew_kurt, axis=0).T

    diagnostics.columns = [
        "Skewness",
        "Kurtosis",
        "Excess Kurtosis",
        "Corrected Skewness",
        "Corrected Excess Kurtosis"
    ]

    return diagnostics



if __name__ == "__main__":
    print(skew_kurt(log_returns))
    print(stats.skew(log_returns, bias=True))
    print(stats.kurtosis(log_returns, fisher=False, bias=True))
    print(stats.kurtosis(log_returns, fisher=True, bias=True))
    print(stats.skew(log_returns, bias=False))
    print(stats.kurtosis(log_returns, fisher=True, bias=False))