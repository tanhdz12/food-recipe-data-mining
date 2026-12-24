"""Check the hand-written algorithms against numpy, scipy and scikit-learn."""
import numpy as np
import pytest
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import cdist
from sklearn import cluster, decomposition, metrics
from sklearn.datasets import make_blobs

from src import cluster_metrics as cm
from src import clustering as cl
from src import distances, ensemble, feature_selection as fs, reduction, scaling, stats

rng = np.random.default_rng(0)
X, y = make_blobs(300, centers=4, n_features=5, cluster_std=1.5, random_state=1)


def test_stats_match_numpy():
    assert np.allclose(stats.variance(X), X.var(0, ddof=1))
    assert np.allclose(stats.covariance_matrix(X), np.cov(X.T))
    assert np.allclose(stats.correlation_matrix(X), np.corrcoef(X.T))
    assert stats.atwater(10, 20, 5) == 190


@pytest.mark.parametrize("ours,theirs", [("euclidean", "euclidean"), ("manhattan", "cityblock"),
                                         ("chebyshev", "chebyshev"), ("cosine", "cosine")])
def test_distances(ours, theirs):
    assert np.allclose(distances.METRICS[ours](X[:40], X[40:90]), cdist(X[:40], X[40:90], theirs), atol=1e-6)


def test_scaling_uses_train_statistics_only():
    tr, te = X[:200], X[200:] + 100
    mm = scaling.MinMax().fit(tr)
    assert mm.transform(tr).min() == 0 and mm.transform(tr).max() == pytest.approx(1)
    assert mm.transform(te).max() > 1
    Z = scaling.ZScore().fit_transform(tr)
    assert np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)


def test_pca_matches_sklearn_and_reconstructs():
    p = reduction.PCA5(5).fit(X)
    s = decomposition.PCA(5).fit(X)
    assert np.allclose(p.eigenvalues_, s.explained_variance_)
    assert np.allclose(np.abs(p.transform(X)), np.abs(s.transform(X)))
    assert np.allclose(p.inverse(p.transform(X)), X)
    q = reduction.PCA5(0.9).fit(X)
    assert q.ratio_[:q.p_].sum() >= 0.9 > q.ratio_[:q.p_ - 1].sum()


def test_kmeans_as_good_as_sklearn():
    lab, W, sse = cl.kmeans(X, 4, n_init=5)
    ref = cluster.KMeans(4, n_init=5, random_state=0).fit(X)
    assert sse <= ref.inertia_ * 1.01
    assert np.allclose(W, [X[lab == k].mean(0) for k in range(4)], atol=1e-3)


@pytest.mark.parametrize("link", ["single", "complete"])
def test_ahc_matches_scipy(link):
    ours, ref = cl.ahc(X, link), sch.linkage(X, link)
    assert np.allclose(ours[:, 2], ref[:, 2], atol=1e-6)
    a, b = cl.cut_tree(ours, 4), sch.fcluster(ref, 4, "maxclust")
    assert metrics.adjusted_rand_score(a, b) == pytest.approx(1)


def test_dbscan_matches_sklearn():
    a, b = cl.dbscan(X, 2.0, 5), cluster.DBSCAN(eps=2.0, min_samples=5).fit(X).labels_
    assert ((a == -1) == (b == -1)).all()
    core = cluster.DBSCAN(eps=2.0, min_samples=5).fit(X).core_sample_indices_
    assert metrics.adjusted_rand_score(a[core], b[core]) == pytest.approx(1)


def test_som_learns():
    short, long = cl.SOM(5, 5, steps=1).fit(X), cl.SOM(5, 5, steps=5000).fit(X)
    assert long.quantization_error(X) < short.quantization_error(X)
    assert long.u_matrix().shape == (5, 5)


def test_cluster_metrics():
    lab = cl.kmeans(X, 3)[0]
    assert cm.davies_bouldin(X, lab) == pytest.approx(metrics.davies_bouldin_score(X, lab))
    assert cm.mutual_information(y, lab) == pytest.approx(metrics.mutual_info_score(y, lab))
    assert cm.nmi(y, lab) == pytest.approx(metrics.normalized_mutual_info_score(y, lab))
    assert cm.rand_index(y, lab) == pytest.approx(metrics.rand_score(y, lab))
    same_y = y[:, None] == y[None]
    same_c = lab[:, None] == lab[None]
    iu = np.triu_indices(len(y), 1)
    assert cm.jaccard(y, lab) == pytest.approx((same_y & same_c)[iu].sum() / (same_y | same_c)[iu].sum())
    D = cdist(X, X)
    assert cm.dunn(X, lab) == pytest.approx(D[~same_c].min() / D[same_c].max())
    assert cm.accuracy(y, (y + 1) % 4) == 1


def test_laplacian_score_prefers_structure():
    B = np.c_[X[:, 0], rng.normal(size=len(X)) * X[:, 0].std()]
    s = fs.laplacian_score(B)
    assert s[0] < s[1]
    # Compare with the literal double sum on a dense matrix.
    A = X[:60]
    D2 = cdist(A, A) ** 2
    nn = np.argsort(D2, 1)[:, 1:6]
    t = np.take_along_axis(D2, nn, 1).mean()
    S = np.zeros((60, 60))
    for i in range(60):
        S[i, nn[i]] = np.exp(-D2[i, nn[i]] / t)
    S = np.maximum(S, S.T)
    d = S.sum(1)
    for r in range(A.shape[1]):
        f = A[:, r]
        mu = (f * d).sum() / d.sum()
        num = ((f[:, None] - f[None]) ** 2 * S).sum() / 2
        assert fs.laplacian_score(A, k=5)[r] == pytest.approx(num / ((f - mu) ** 2 * d).sum())


def test_wrapper_search_finds_best_subset():
    gain = np.array([3, 1, -2, 0.5])
    score = lambda cols: gain[cols].sum()
    f, b = fs.forward_search(score, 4), fs.backward_search(score, 4)
    assert set(max(f, key=lambda t: t[1])[0]) == {0, 1, 3}
    assert set(max(b, key=lambda t: t[1])[0]) == {0, 1, 3}


def test_ensemble_theory_and_vote():
    assert ensemble.ensemble_error(0.35, 25) == pytest.approx(0.06, abs=0.005)
    assert ensemble.ensemble_error(0.5, 25) == pytest.approx(0.5)
    sim = (rng.random((200000, 5)) < 0.3).sum(1) >= 3
    assert ensemble.ensemble_error(0.3, 5) == pytest.approx(sim.mean(), abs=0.005)
    P = np.array([[0, 1, 2], [0, 1, 1], [1, 1, 0]])
    assert ensemble.majority_vote(P).tolist() == [0, 1, 2]
