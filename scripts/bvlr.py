##this is the function for fitting the relative stabilities for each catalytic species
## the two descriptors
from sklearn import linear_model


def bireg_single(t1, filename):
    """
    args:
    t1: relative stability of the target species
    filename: id of the species
    returns:
    [A1,A2]: the coefficients of the fitted model
    b: intercept of the fitted model
    R2: the correlation coefficient
    MAE: mean absolute error of the model
    """
    xx1 = []
    xx2 = []
    y = []
    cat = []
    z1 = dG_int2
    z2 = dG_int4
    name = cat_id
    for i in range(len(t1)):
        if (
            z1[i] < 100 and z2[i] < 100 and t1[i] < 100
        ):  # missing value always leads to a big no. > 100(for safety)
            xx1.append(z1[i])  ## feature 1
            xx2.append(z2[i])  ## feature 2
            y.append(t1[i])
            cat.append(name[i])
    X = np.column_stack((xx1, xx2))
    reg = linear_model.LinearRegression()
    reg.fit(X, y)
    r2 = reg.score(X, y)
    mae = np.mean(abs(y - reg.predict(X)))
    print(reg.coef_, reg.intercept_, reg.score(X, y), mae)
    print(list(zip(cat, y, reg.predict(X))))
    fig, ax = plt.subplots(figsize=(3, 4))
    ax.scatter(y, reg.predict(X), s=100, color="black", alpha=0.5)
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),
        np.max([ax.get_xlim(), ax.get_ylim()]),
    ]
    ax.plot(lims, lims, "k-", alpha=0.75, zorder=0)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Reference (kcal/mol)")
    ax.set_ylabel("Predicted (kcal/mol)")
    df13 = pd.DataFrame(data=[y, reg.predict(X)]).T
    df13.to_csv(f"{filename}.csv", index=None, header=["comp", "pred"])
    plt.tight_layout()
    # name = str(t2)[3:]
    fig.savefig(f"{filename}.png", dpi=300)
    return (reg.coef_, reg.intercept_, reg.score(X, y), mae)
