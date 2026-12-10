"""Aligned price/return dependence summaries."""


def joint_statistics(frame):
    if frame.empty or frame.isna().any().any():
        raise ValueError("Joint statistics require nonempty, fully aligned observations")
    if frame.columns.duplicated().any() or frame.index.has_duplicates:
        raise ValueError("Joint statistics require unique symbols and dates")
    return {
        "correlation": frame.corr(method="pearson"),
        "spearman_correlation": frame.corr(method="spearman"),
        "covariance": frame.cov(ddof=1),
        "observation_count": len(frame),
        "symbols": list(frame.columns),
    }
