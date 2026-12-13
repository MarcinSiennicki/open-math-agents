# Upper bound for the simple-cubic dimer entropy

The upper endpoint is for the natural-log entropy per lattice site of close-packed dimers. The lower endpoint 0.440 is the one-sided allowance in the problem brief. The program generates a positive trial vector and verifies every row of the transfer in a one-core Python 3.12 and NumPy replay. It uses no external files or network.

The local transfer replay covered 388,934,370 orbits in 486.294 seconds under the 2 GiB limit. Its exact integer ratio ceiling was 8,495,076. Applying the rounding bound below gives [0.440, 0.4517872105]. The declared upper endpoint is 0.4517874.

## Quotient and central sector

Map the three generators of the cubic lattice to $(7,0),(9,0),(11,1)$ in $\mathbb Z/M\times C_3$, where $M>22$ is even. These steps generate the quotient, and longitudinal parity makes it bipartite. If $\Gamma$ is the kernel, the quotients by $2^j\Gamma$ cover this graph by chains of bipartite double covers. Project a matching from a double cover. Its projection consists of doubled edges and even alternating cycles. For each projected multiset there are at most as many lifted matchings as ordered pairs of base matchings. The normalized log count therefore decreases under these covers.

The normalized log count on the large covers bounds the free-box entropy from below in the limit. In a fundamental parallelepiped, fill disjoint aligned even boxes entirely inside the boundary by arbitrary free-box matchings. Keep the reference dimers along the first coordinate in the uncovered part. Each box contains whole reference dimers and the reference matching descends for $j\geq1$. For fixed box size the lost proportion tends to zero as $j$ grows. Then send the box size to infinity. Consequently $\ell_3\leq \log Z_M/(3M)$ for the matching count $Z_M$ of each initial quotient.

The transfer records the 33 occupancies in the next 11 columns of three sites. A closed history counts one matching. In the parity-coded state, one column switches weight $k$ to $33-k$. The traces of the paired sectors agree for even $M$ by cyclically moving the first factor past the other factors. Write $a_k$ for the sum of all entries of the $M$-column transfer restricted to rows of weight $k$. Superpose a red open-interval matching in sector $k$ with a blue one in sector $33-k$. Represent each boundary occupancy by a half-edge to a distinct exterior leaf of the opposite parity. For a fixed uncolored union, left-left paths contribute zero to the difference of the two left weights. A left-right path contributes either $+1$ or $-1$ with independent color choice. Cycles, doubled edges and paths meeting no left endpoint leave the difference fixed at zero. Thus the number of colorings of that union is maximized at the central feasible differences $\pm1$, and $a_k a_{33-k}\le a_{16} a_{17}$. Each paired sector trace is at most the geometric mean of its entry sums, so $Z_M\le34\sqrt{a_{16}a_{17}}$.

The weight-16 and weight-17 blocks of the two-column transfer have the same nonzero spectrum by the rectangular product identity. Along multiples of 22 columns, the spectral-radius formula for the central entry sums gives $\ell_3\le \log \rho(A)/66$, where $A$ is the weight-16 transfer over 22 columns.

## Two sweeps and the certificate

The parity-coded state is updated in absolute coordinates. Discarding an occupied head or choosing the longest edge at a free head preserves the recycled bit. A shorter edge switches one occupied-coded bit and one unoccupied-coded bit. Its action on a column vector is a positive shear, applied in reverse site order. The two shorter alternatives at one site cannot feed one another. The change of coordinates at the end of 11 columns is global complementation and a lane rotation. In the two-sweep program the complementation reverses the direction of the shears between phases. Lane rotation commutes and disappears on a rotation-invariant trial. Starting the proof from the opposite phase reverses the two factors, which preserves the nonzero spectrum.

Rotation acts freely on weight-16 masks since 16 is not divisible by three. The first nonuniform column fixes an orientation and gives 388,934,370 stored representatives. Updates on a fixed anchor are blockwise shears. When the anchor can move, freezing the exterior leaves at most three local two-state switches. Their supports are counted once. An all-uniform exterior is treated by summing the branches on true rotation orbits. These procedures were compared on unequal integer trials with full-state small transfers.

The seed, polynomial, and compressed encoding only propose a positive vector. The proof begins with the decoded binary32 values $q$ and applies two unscaled sweeps. The seven groups per sweep that touch either of the first two anchor columns have at most three addition levels, including the uniform-exterior exception. The other fifteen groups have at most seven additions along a dependency path. The path length through two sweeps is therefore at most 252.

For a positive normal binary32 result $r$, round-to-nearest puts the exact sum at most half the gap to the next value above $r$. This gap is at most $2^{-23}r$, so the exact sum is at most $(1+2^{-24})r$. The decoded values and final values are checked to be positive and normal. The intermediate values stay normal because the proof uses only positive additions. If $y$ is the computed image, it follows that $Aq\le (1+2^{-24})^{252}y$. Integer significands and bounded exponent shifts yield a per-row ceiling of $2^{-20}y_i/q_i$. With the maximum $b$, Collatz's inequality gives

$$
\rho(A)\le b\,2^{20}(1+2^{-24})^{252}.
$$

A rational Taylor lower sum through degree 210 checks that this expression lies below $\exp(66u)$ for the reported decimal upper endpoint $u$. The seed data consists of fitted motif coefficients and charge offsets. The source lists one decimal coefficient per three-lane rotation orbit of each four-column motif. The 128-row codec selects a common packing budget across all tiles. The code regenerates the seed lookup tables and checks the actual decoded vector. No accuracy assumption on the seed, extrapolation or quantization enters the proof.

The double-cover method follows [He](https://arxiv.org/abs/2607.28810). The central-sector and positive shear arguments build on [PR #240924](https://github.com/lefttosolve2/open-math-agents/pull/240924). The pending upper endpoint used as the comparison is from [PR #250782](https://github.com/lefttosolve2/open-math-agents/pull/250782).
