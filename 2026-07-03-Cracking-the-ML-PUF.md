---
layout: post
title: "Cracking the ML PUF"
date: 2026-07-03
---

\begin{abstract}
    \centering
    This blog is written to discuss the solution to a very interesting \textbf{ Assignment} of course \textbf{CS771} offered in \textbf{2024-25 IInd Semester} where we were tasked to crack an \textbf{ML-PUF} using a linear model. Our complete approach along with the associated results are mentioned below.
\end{abstract}

\section{Problem 1.1 – Part 1: Deriving a Linear Model for ML-PUF}

\textbf{Objective:} We aim to show how a single linear model can be used to predict the output of a Multi-Level Physically Unclonable Function (ML-PUF), which uses two arbiter PUFs and outputs the XOR of their responses.

We are required to construct:
\begin{itemize}
    \item A mapping $\tilde{\phi}: \{0,1\}^8 \rightarrow \mathbb{R}^{\tilde{D}}$ that depends only on the input challenge $c$ (and possibly universal constants), and
    \item A linear model $(\tilde{\mathbf{w}}, \tilde{b}) \in \mathbb{R}^{\tilde{D}} \times \mathbb{R}$ that depends on PUF-specific parameters (e.g., delays),
\end{itemize}
such that the ML-PUF response $r(c)$ can be written as:
\[
r(c) = \frac{1 + \mathrm{sign}(\tilde{\mathbf{w}}^\top \tilde{\phi}(c) + \tilde{b})}{2}
\]

% \subsection*{Step 1: Feature Mapping for Arbiter PUF}
\subsection*{Step 1: Linear Model for Individual Time Delays}

We need to show that the \textbf{Response0} and \textbf{Response1} can be linearly modelled for which we first need to prove that the individual time delays (upper \& lower) for both \textbf{PUF-0} and \textbf{PUF-1} can be predicted by a linear model.
\\
The corresponding proof is given below:
\\
\begin{equation} \label{eq:first}
t_i^u = (1-z_i)\cdot(t_{i-1}^u+p_i) + z_i\cdot(t_{i-1}^l+s_i)
\end{equation}
\begin{equation} \label{eq:second}
t_i^l = (1-z_i)\cdot(t_{i-1}^l+q_i) + z_i\cdot(t_{i-1}^u+r_i)
\end{equation}

\[\Delta_i\;=\;d_i\cdot\Delta_{i-1}\;+\;\alpha_i\cdot d_i\;+\;\beta_i\]

we can safely set $t_0^u=0$ and $t_0^l=0$. (absorb initial delays into p1, q1, r1 and s1)\\
with continued observation, we obtain the following recurring pattern:
\begin{equation} \label{eq:third}
\Rightarrow \Delta_i = \begin{cases} 
0 & \text{if } i = 0 \\
\left( \sum_{j=1}^{i} w_j x_{ji} \right) + b_i & \text{if } i \neq 0
\end{cases}
\end{equation}
where: 
\begin{align*}
& \Rightarrow x_{ji} = \prod_{r=j}^{i} d_r \\
& \Rightarrow w_j = \begin{cases}
\alpha_1 & \text{if } j = 1 \\
\alpha_j + \beta_{j-1} & \text{if } j \neq 1
\end{cases} \\
& \Rightarrow b_i = \beta_i
\end{align*}
We can rewrite equation \eqref{eq:first} as follows:
\begin{align}
& \Rightarrow t_i^u - t_{i-1}^u = p_i + z_i \cdot (s_i - p_i) - z_i \cdot \Delta_{i-1}
\end{align}
Summing the above equation over all values of i yields:
\begin{align}
& \Rightarrow \sum_{i=1}^{8} (t_i^u\;-\;t_{i-1}^u)\;=\;\sum_{i=1}^{8} z_i\cdot(s_i-p_i)\;-\;\sum_{i=2}^{8} z_i\cdot\Delta_{i-1}\;+\;\sum_{i=1}^{8} p_i
\end{align}
Expanding $\Delta_{i-1}$ using equation \eqref{eq:third}, we obtain:
\begin{align}
& \Rightarrow t_{8}^u\;-\;t_0^u\;=\;\sum_{i=1}^{8} z_i\cdot(s_i-p_i)\;+\;\sum_{i=1}^{8} p_i\;-\;\sum_{i=2}^{8}z_i\cdot b_{i-1}\;-\;\sum_{i=2}^{8}\sum_{j=1}^{i-1}z_i w_j x_{j(i-1)}
\end{align}
Assuming $t_0^u=0$ and $b_0=0$, the above equation can be expressed as:

\begin{align}
& \Rightarrow t_{8}^u = \sum_{i=1}^{8} (s_i - p_i - b_{i-1}) \cdot z_i + \sum_{i=1}^{8} p_i - \sum_{j=1}^{7} w_j \left( \sum_{i=j+1}^{8} z_i x_{j(i-1)} \right) \\
& \Rightarrow t_{8}^u = \sum_{i=1}^{8} (s_i - p_i - b_{i-1}) \cdot z_i + \sum_{j=1}^{7} w_j \left( -\sum_{i=j+1}^{8} z_i x_{j(i-1)} \right) + \sum_{i=1}^{8} p_i \label{eq:final}
\end{align}
The equation above, as evident, takes the form $W^T \phi(\textbf{z}) + b = t^u(z)$,indicating that a linear model can predict the time for the upper signal to reach the finish line.

Please note that:
\begin{align*}
& \Rightarrow t^u(\textbf{z}) = t_{8}^u\\
& \Rightarrow \phi(\textbf{z}) = (\phi_i)_{15\times 1} \in \mathbb{R}^{15} \\
& \Rightarrow W = (w_i)_{15 \times 1} \\
& \Rightarrow \phi_i = \begin{cases}
-\sum_{j=i+1}^{7} z_j x_{i(j-1)} & \text{if } 1\leq i \leq 7 \\
z_{i-7} & \text{if } 8 \leq i \leq 15
\end{cases} \\
& \Rightarrow w_i = \begin{cases} 
w_i & \text{if } 1 \leq i \leq 7 \\
s_{i-7}-p_{i-7}-b_{i-8} & \text{if } 8 \leq i \leq 15
\end{cases} \\
& \Rightarrow b = \sum_{i=1}^{8} p_i
\end{align*}

The final equation:
\begin{align*}
\boxed{t_{8}^u = \sum_{i=1}^{8} (s_i - p_i - b_{i-1}) \cdot z_i + \sum_{j=1}^{7} w_j \left( -\sum_{i=j+1}^{8} z_i x_{j(i-1)} \right) + \sum_{i=1}^{8} p_i}
\end{align*}
demonstrates that the upper signal's time to reach the finish line, $t^u$(\textbf{z}), can be predicted using a linear model with the aforementioned model parameters and feature vectors.


% Each arbiter PUF can be modeled as a function of the input challenge $c \in \{0,1\}^8$.
% \text{Then, we construct } $\tilde{\phi}(c)$ \text{ by including:}
% \begin{itemize}
%   \item \textbf{First-order terms: } $x_i$
%   \item \textbf{Second-order terms: } $x_i x_j$ \text{ for } $i \leq j$
%   \item \textbf{Third-order terms: } $x_i x_j x_k$ \text{ for } $i \leq j \leq k$
% \end{itemize}
% Where, given a challenge vector \( c \in \{0,1\}^8 \), we define 
% \[
% x_i = 1 - 2c_i \in \{-1, +1\}, \quad \text{for } i = 1, \dots, 8
% \]
% Our extracted feature will look like the following:
% \newline
% $\tilde{\phi}(c) = [x_1, \ldots, x_8, x_1x_1, x_1x_2, \ldots, x_8x_8, x_1x_1x_1, \ldots, x_8x_8x_8]^T

% This feature map captures the behavior of delay-based transitions through the multiplexer chain. For an arbiter PUF, the delay difference between upper and lower paths can be predicted as:
% \[
% \tau = \mathbf{w}^\top \phi(c) + b
% \quad \text{and } R = \frac{1 + \mathrm{sign}(\tau)}{2}
% \]

\subsection{Step 2: Modelling the ML-PUF Output}
We begin by modeling the signal delays in both upper and lower paths of two Arbiter PUFs using a shared feature vector $\phi(z)$, which depends only on the challenge $z$.

\begin{align*}
t_1^l(z) &= W_a^T \phi(z) + b_a \\
t_0^l(z) &= W_b^T \phi(z) + b_b \\
t_1^u(z) &= W_c^T \phi(z) + b_c \\
t_0^u(z) &= W_d^T \phi(z) + b_d
\end{align*}

The feature vector $\phi(z)$ is defined as:

\[
\phi = 
\begin{bmatrix}
-\sum\limits_{j=2}^7 z_j \prod\limits_{r=1}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=3}^7 z_j \prod\limits_{r=2}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=4}^7 z_j \prod\limits_{r=3}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=5}^7 z_j \prod\limits_{r=4}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=6}^7 z_j \prod\limits_{r=5}^{j-1} (1 - 2z_r) \\
-z_7(1 - 2z_6) \\
z_1 \\
z_2 \\
\vdots \\
z_7 \\
z_8 
\end{bmatrix}
\]

Here it should be noted that: \\
\begin{align*}
\phi_7 = -\sum_{j=8}^7 z_j \cdot x_{7(j-1)} = 0 \quad \text{(since the sum is empty)}
\end{align*}
\\
\[
\text{Thus the final dimension of } \phi(z) \text{ will be 14 only, i.e., } \phi \in \mathbb{R}^{14}
\]

Define delay differences:

\begin{align*}
\Delta_1(z) &= t_0^u(z) - t_1^u(z) = (W_d - W_c)^T \phi(z) + (b_d - b_c) = W_1^T \phi(z) + b_1 \\
\Delta_0(z) &= t_0^l(z) - t_1^l(z) = (W_b - W_a)^T \phi(z) + (b_b - b_a) = W_0^T \phi(z) + b_0
\end{align*}

% Intermediate responses:

% \[
% r_1(z) = \frac{1 + \text{sign}(\Delta_1(z))}{2}, \quad
% r_0(z) = \frac{1 + \text{sign}(\Delta_0(z))}{2}
% \]

% Final ML-PUF response:

% \[
% r(z) = r_0(z) \oplus r_1(z) = \frac{1 + \text{sign}(-\Delta_0(z) \cdot \Delta_1(z))}{2}
% \]

Augmenting feature and weight vectors:

\[
\tilde{\phi}(z) = 
\begin{bmatrix}
\phi(z) \\
1
\end{bmatrix}
\in \mathbb{R}^{15}, \quad
\tilde{W}_0 = 
\begin{bmatrix}
W_0 \\
b_0
\end{bmatrix}, \quad
\tilde{W}_1 = 
\begin{bmatrix}
W_1 \\
b_1
\end{bmatrix}
\]

Now,

\[
\Delta_0(z) = \tilde{W}_0^T \tilde{\phi}(z), \quad \Delta_1(z) = \tilde{W}_1^T \tilde{\phi}(z)
\]

Thus,

\[
\Delta_0(z) \cdot \Delta_1(z) = \tilde{W}_0^T \tilde{\phi}(z) \tilde{\phi}(z)^T \tilde{W}_1
\]

Final response:

\[
\boxed{
r(z) = \frac{1 + \text{sign}\left(- \tilde{W}_0^T \tilde{\phi}(z) \tilde{\phi}(z)^T \tilde{W}_1 \right)}{2}
}
\]

Define a lifted feature space:

\[
\tilde{\phi}'(z) = \text{vec}(\tilde{\phi}(z) \tilde{\phi}(z)^T) \in \mathbb{R}^{D}
\]

with corresponding weight vector $\tilde{W}$ such that:

\[
\boxed{
r(z) = \frac{1 + \text{sign}(\tilde{W}^T \tilde{\phi}'(z))}{2}
}
\]

This proves that the ML-PUF response can be linearly predicted in a transformed feature space.

% \subsection*{Step 2: Modeling the ML-PUF Output}

% The ML-PUF output $r(c)$ is computed as the XOR of the outputs of two such PUFs:
% \[
% r(c) = R_0 \oplus R_1
% \]
% Let $R_0 = \frac{1 + \mathrm{sign}(\mathbf{w}_0^\top \phi(c))}{2}$ and
% $R_1 = \frac{1 + \mathrm{sign}(\mathbf{w}_1^\top \phi(c))}{2}$.

% Then the ML-PUF response is:
% \[
% r(c) = R_0 \oplus R_1 = \frac{1 - \mathrm{sign}(\mathbf{w}_0^\top \phi(c)) \cdot \mathrm{sign}(\mathbf{w}_1^\top \phi(c))}{2}
% \]

% \subsection*{Step 3: Linearizing the Product of Signs}

% We linearize the product $\mathrm{sign}(\mathbf{w}_0^\top \phi(c)) \cdot \mathrm{sign}(\mathbf{w}_1^\top \phi(c))$ using the identity:
% \[
% (\mathbf{a}^\top x)(\mathbf{b}^\top x) = (\mathbf{a} \otimes \mathbf{b})^\top (x \otimes x)
% \]
% Define:
% \[
% \tilde{\phi}(c) = \phi(c) \otimes \phi(c) \in \mathbb{R}^{64}
% \quad \text{and} \quad
% \tilde{\mathbf{w}} = -(\mathbf{w}_0 \otimes \mathbf{w}_1) \in \mathbb{R}^{64}
% \]
% This yields:
% \[
% \mathrm{sign}(\tilde{\mathbf{w}}^\top \tilde{\phi}(c)) = -\mathrm{sign}(\mathbf{w}_0^\top \phi(c)) \cdot \mathrm{sign}(\mathbf{w}_1^\top \phi(c))
% \]

% So, the ML-PUF response can now be written as:
% \[
% r(c) = \frac{1 + \mathrm{sign}(\tilde{\mathbf{w}}^\top \tilde{\phi}(c))}{2}
% \]

% \subsection*{Conclusion}

% We have constructed a map $\tilde{\phi}: \{0,1\}^8 \rightarrow \mathbb{R}^{64}$ which depends only on the challenge $c$, and a weight vector $\tilde{\mathbf{w}} \in \mathbb{R}^{64}$ (which depends on the PUF-specific parameters), such that the ML-PUF output is predicted exactly as:
% \[
% r(c) = \frac{1 + \mathrm{sign}(\tilde{\mathbf{w}}^\top \tilde{\phi}(c) + \tilde{b})}{2}
% \]
% Here, we can set $\tilde{b} = 0$ without loss of generality since any bias term can be incorporated into the delays. This shows that a linear model exists in a higher-dimensional feature space that can perfectly predict the ML-PUF response.


\section{Problem 1.1 – Part 2: Dimensionality Required to Predict ML-PUF Responses}

\textbf{Objective:} Determine the dimensionality $\tilde{D}$ of the feature space required to predict the output of an ML-PUF using a single linear model.

\subsection{Step 1: Dimensionality of the Feature Map}
The feature map $\phi(x)$ can be written as:
\[
\tilde{\phi} = 
\begin{bmatrix}
-\sum\limits_{j=2}^7 z_j \prod\limits_{r=1}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=3}^7 z_j \prod\limits_{r=2}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=4}^7 z_j \prod\limits_{r=3}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=5}^7 z_j \prod\limits_{r=4}^{j-1} (1 - 2z_r) \\
-\sum\limits_{j=6}^7 z_j \prod\limits_{r=5}^{j-1} (1 - 2z_r) \\
-z_7(1 - 2z_6) \\
z_1 \\
z_2 \\
\vdots \\
z_7 \\
z_8 \\
1
\end{bmatrix}
\]

% The following transformations applied to individual elements of the feature map before training yield equivalent predictions:
% \begin{itemize}
%     \item Subtracting a constant from any feature $\phi_i$ only shifts the bias term from $b$ to $b + W_i$.
%     \item Rewriting a feature as $\phi_j = \phi_i + f(z)$ and then simplifying it to $\phi_j = f(z)$ results in a weight update from $W_i$ to $W_i + W_j$.
% \end{itemize}

% Using these observations, the feature map simplifies to:
% \begin{equation}
% \phi(z) = \begin{bmatrix}
% d_1 \\
% \vdots \\
% d_8\\
% d_2d_1 \\
% d_3d_2d_1 \\
% \vdots \\
% d_8d_7d_6 \ldots d_1
% \end{bmatrix}
% \end{equation}

% Given that 
% \[
% d_i = (1 - 2z_i) \in \{+1, -1\} \Rightarrow d_i^2 = 1,
% \]
% we analyze the final response function:
% \[
% \boxed{
% \mathbf{r}(\mathbf{z}) = \frac{1 + \mathrm{sign} \left( -\tilde{\mathbf{W}}_0^T \tilde{\phi}(\mathbf{z})\tilde{\phi}^T(\mathbf{z})\tilde{\mathbf{W}}_1 \right)}{2}
% }
% \]

The dimensionality $D$ of the resulting feature space is determined by the number of distinct elements in the outer product $\tilde{\phi}(z) \tilde{\phi}^T(z)$, where
\[
\tilde{\phi}(z) \tilde{\phi}^T(z) = [\phi(z), 1] \cdot [\phi(z), 1]^T
\]
% \begin{bmatrix}
% d_1^2 & d_1d_2 & \dots & d_1 & \dots \\
% d_2d_1 & d_2^2 & \dots & d_2 & \dots \\
% \vdots & \vdots & \ddots & \vdots & \\
% d_1 & d_2 & \dots & d_1^2d_2^2 & \dots \\
% \vdots & \vdots & & \vdots & 1
% \end{bmatrix}
% \]

Key observations:
\begin{itemize}
    \item Firstly, the final \textbf{feature matrix} will be symmetric. Hence, can take only the upper or lower triangle of it as the simplified feature space.
    \item There will be some other redundant terms as well which can be eliminated.
\end{itemize}

Thus, finally, we can calculate the dimensionality of the feature space as:
\\
\[
\boxed{\textbf{D = (15*(15+1))/2 = 105}}
\]


% \subsection*{Step-by-Step Calculation}
% Given a challenge vector \( c \in \{0,1\}^8 \), we define the bipolar transformation:
% \[
% x_i = 1 - 2c_i \in \{-1, +1\}, \quad \text{for } i = 1, \dots, 8
% \]
% We proposed an alternative mapping $\tilde{\phi}(c)$ that expands the feature space to include nonlinear monomials up to degree 3 over the bipolar-transformed challenge bits.
% Our extracted feature will look like this:
% \newline
% $\tilde{\phi}(c) = [x_1, \ldots, x_8, x_1x_1, x_1x_2, \ldots, x_8x_8, x_1x_1x_1, \ldots, x_8x_8x_8]^T$
% As mentioned before  we construct the feature map \(\tilde{\phi}(c)\) using:
% \begin{itemize}
  

%     \item All \textbf{first-order terms: } \( x_i \)
%     \item All \textbf{second-order terms: } \( x_i x_j \) for \( i \leq j \)
%     \item All \textbf{third-order terms: } \( x_i x_j x_k \) for \( i \leq j \leq k \)

% \end{itemize}
% \newpage
% We now compute the total dimensionality \(\tilde{D}\) of this feature map:

% \subsection*{First-Order Terms}
% There are 8 first-order terms, one for each variable:
% \[
% \text{Count}_{1^{\text{st}}} = \binom{8}{1} = 8
% \]

% \subsection*{Second-Order Terms}
% We include all pairs \((i, j)\) such that \(i \leq j\). This is the count of combinations with replacement:
% \[
% \text{Count}_{2^{\text{nd}}} = \binom{8 + 1}{2} = \binom{9}{2} = 36
% \]

% \subsection*{Third-Order Terms}
% We include all triples \((i, j, k)\) such that \(i \leq j \leq k\). This is the count of size-3 multisets from 8 variables:
% \[
% \text{Count}_{3^{\text{rd}}} = \binom{8 + 3 - 1}{3} = \binom{10}{3} = 120
% \]

% \subsection*{Total Dimension}
% Adding all the contributions:
% \[
% \tilde{D} = 8 + 36 + 120 = \boxed{164}
% \]

% Thus, the feature map \(\tilde{\phi}(c)\) maps an 8-bit challenge into a 164-dimensional real-valued feature vector.


% \subsection*{Final Answer}

% The dimensionality required by the linear model to predict the ML-PUF response is:
% \[
% \boxed{\tilde{D} = 164}
% \]
% This richer representation allows a linear classifier to model the ML-PUF response function more flexibly and this higher-dimensional map empirically performs well for learning the XOR response in practice.


\section{Problem 1.1 – Part 3: Using Kernel SVM Instead of Manual Feature Maps}

\textbf{Objective:} To determine a suitable kernel function and its parameters for a kernel SVM that uses the original challenge vectors $c \in \{0,1\}^8$ as input, and still achieves perfect classification for the ML-PUF problem.

\subsection*{Step 1:Analysis}

In previous parts, we constructed a feature map $\tilde{\phi}(c) = \phi(c) \otimes \phi(c)$ to linearize the product of sign functions corresponding to two arbiter PUFs. This map effectively captures all \textbf{second order \& higher order interactions} between elements of the transformed vector $\phi(c)$, which itself is a nonlinear function of $c$.

However, if we restrict ourselves to directly using the binary challenge $c \in \{0,1\}^8$ as input, then we must rely on the kernel itself to implicitly compute higher-order feature interactions.

\subsection*{Step 2: Choice of Kernel}

To capture all quadratic interactions between the binary bits of the challenge vector $c$, we choose the \textbf{polynomial kernel of degree 2}:
\[
K(c_i, c_j) = (\langle c_i, c_j \rangle + \text{coef0})^2
\]
A polynomial kernel of degree 2 is the minimum requirement to capture XOR-like behavior in ML-PUF modeling, because XOR involves second-order (quadratic) interactions between input features. Using a degree-2 kernel allows the SVM to represent these interactions directly, making it capable of learning the final response with high accuracy while avoiding unnecessary model complexity. Higher-degree kernels may work, but are computationally heavier and not necessary for XOR-like logic.

This kernel expands to:
\[
K(c_i, c_j) = \langle c_i, c_j \rangle^2 + 2 \cdot \text{coef0} \cdot \langle c_i, c_j \rangle + \text{coef0}^2
\]
which includes:
\begin{itemize}
    \item All pairwise product terms $c_{i,m} \cdot c_{i,n}$ (i.e., second-order monomials),
    \item Linear terms $c_{i,m}$, and
    \item A constant bias term.
\end{itemize}
These terms allow the kernel SVM to operate in the same effective feature space as $\tilde{\phi}(c)$, enabling it to model the XOR of two sign functions (i.e., the ML-PUF response). 

\subsection*{Step 3: Recommended Kernel and Parameters}

\begin{itemize}
    \item \textbf{Kernel type:} Polynomial kernel
    \item \textbf{Degree:} 2
    \item \textbf{coef0:} 1 (to include bias terms)
    \item \textbf{gamma:} Default (can be set to $1 / \text{num\_features} = 1/8$)
\end{itemize}

\subsection*{Step 4: Conclusion}

A kernel SVM using the polynomial kernel of degree 2:
\[
K(c_i, c_j) = (\langle c_i, c_j \rangle + 1)^2
\]
is capable of perfectly classifying the ML-PUF responses when trained on the original 8-bit binary challenge vectors, without requiring any manual transformation or domain-specific feature maps. This is because the kernel implicitly computes the necessary second-order feature interactions required for linear separability in a higher-dimensional space.

\section{Problem 1.2 – Part 4: Individual Dealys from Linear Model Weights}
\textbf{Objective:} Given a weight vector containing 64 weights we need to find the 256(64x4) delays associated with 64 stages of the Arbiter-PUF.

\subsection*{Step1: Finding Relation between Individual Delays and Weights}
Given a linear model representation of an Arbiter PUF:

\[
w_0 = \alpha_0, \quad
w_i = \alpha_i + \beta_{i-1} \quad \text{for } i = 1, \dots, 63, \quad
b = \beta_{63}
\]

where each $\alpha_i$ and $\beta_i$ are defined in terms of delay variables as:

\[
\alpha_i = \frac{p_i - q_i + r_i - s_i}{2}, \quad
\beta_i = \frac{p_i - q_i - r_i + s_i}{2}
\]

Our goal is to recover the 256 non-negative delay values:

\[
x = [p_0, \dots, p_{63}, \; q_0, \dots, q_{63}, \; r_0, \dots, r_{63}, \; s_0, \dots, s_{63}]^\top \in \mathbb{R}^{256}
\]

that recreate the given model vector:

\[
b = [w_0, w_1, \dots, w_{63}, \; b]^\top \in \mathbb{R}^{65}
\]

Define a sparse matrix $A \in \mathbb{R}^{65 \times 256}$ such that:

\[
Ax = b
\]

\subsection*{Step 2: Creating the Optimization Problem}

We solve the following non-negative least squares problem:

\[
\begin{aligned}
\min_{x \in \mathbb{R}^{256}} \quad & \|Ax - b\|_2^2 \\
\text{subject to} \quad & x \geq 0
\end{aligned}
\]

This convex optimization problem yields a set of non-negative delay values consistent with the Arbiter PUF linear model. A system of equations Ax = b can be inverted in many ways
\begin{itemize}
    \item Solving the linear system \( A\mathbf{x} = \mathbf{b} \) using a linear algebra solver, e.g., \texttt{numpy.linalg.solve}
    \item Solving least squares \( \min_{\mathbf{x}} \|A\mathbf{x} - \mathbf{b}\|_2^2 \), e.g., \texttt{sklearn.linear\_model.LinearRegression}
    \item Solving ridge regression \( \min_{\mathbf{x}} \lambda \|\mathbf{x}\|_2^2 + \|A\mathbf{x} - \mathbf{b}\|_2^2 \), e.g., \texttt{sklearn.linear\_model.Ridge}
    \item Custom hand-crafted solver
\end{itemize}

\subsection{Solving the Optimization Problem}
For this problem, we specifically designed a custom hand-crafted solver which used the \textbf{PGD algorithm} to find the solution of the above linear equation. The complete method has been described below:

\subsection*{Problem Formulation}
Given a weight vector \(\mathbf{w} \in \mathbb{R}^{65}\), solve:
\[
\min_\mathbf{x} \|\mathbf{A}\mathbf{x} - \mathbf{w}\|_2^2 \quad \text{subject to} \quad \mathbf{x} \geq 0,
\]
where \(\mathbf{x} = [\mathbf{p}^T, \mathbf{q}^T, \mathbf{r}^T, \mathbf{s}^T]^T \in \mathbb{R}^{256}\) concatenates four delay vectors, and \(\mathbf{A} \in \mathbb{R}^{65 \times 256}\) encodes the linear relationships:
\[
\mathbf{A} = \begin{bmatrix}
\mathbf{A}_\alpha & \mathbf{A}_\beta
\end{bmatrix}.
\]

\subsection*{Delay-Weight Mapping}
\begin{itemize}
\item For \(i = 0\):
  \[
  w_0 = \frac{p_0 - q_0 + r_0 - s_0}{2}.
  \]
\item For \(i = 1, \dots, 63\):
  \[
  w_i = \frac{p_i - q_i + r_i - s_i}{2} + \frac{p_{i-1} - q_{i-1} - r_{i-1} + s_{i-1}}{2}.
  \]
\item For the bias (\(i = 64\)):
  \[
  b = \frac{p_{63} - q_{63} - r_{63} + s_{63}}{2}.
  \]
\end{itemize}

\subsection*{Projected Gradient Descent}
Hyperparameters: learning rate \(\eta = 10^{-2}\), convergence tolerance \(\epsilon = 10^{-6}\), maximum iterations \(\text{max\_iter}=1000\).

\begin{enumerate}
\item Initialize \(\mathbf{x}_0 = \mathbf{0}\).
\item Compute gradient:
  \[
  \nabla f(\mathbf{x}) = 2\,\mathbf{A}^\top\bigl(\mathbf{A}\mathbf{x} - \mathbf{w}\bigr).
  \]
\item Update with projection:
  \[
  \mathbf{x}_{k+1} = \max\!\bigl(\mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k),\,0\bigr),
  \]
  where \(\eta\) is the \emph{step size} (learning rate).
\item Stop when 
  \[
  \|\mathbf{x}_{k+1} - \mathbf{x}_k\|_2 < \epsilon,
  \]
  where \(\epsilon\) is the \emph{convergence tolerance}, or when \(k = \text{max\_iter}\).
\end{enumerate}


% \subsection*{Projected Gradient Descent}
% \begin{enumerate}
% \item Initialize \(\mathbf{x}_0 = \mathbf{0}\).
% \item Compute gradient:
%   \[
%   \nabla f(\mathbf{x}) = 2\mathbf{A}^T(\mathbf{A}\mathbf{x} - \mathbf{w}).
%   \]
% \item Update with projection:
%   \[
%   \mathbf{x}_{k+1} = \max(\mathbf{x}_k - \eta \nabla f(\mathbf{x}_k), 0).
%   \]
% \item Stop when \(\|\mathbf{x}_{k+1} - \mathbf{x}_k\|_2 < \epsilon\).
% \end{enumerate}

\subsection*{Matrix Structure}
% The matrix \(\mathbf{A}\) is constructed as:
% \[
% \mathbf{A} = \begin{bmatrix}
% \mathbf{A}_0 & \cdots & \mathbf{0} \\
% \vdots & \ddots & \vdots \\
% \mathbf{0} & \cdots & \mathbf{A}_{64}
% \end{bmatrix},
% \]
% where each row \(\mathbf{A}_i\) enforces the delay-weight relationship for \(w_i\).

The matrix \( A \) encodes the linear relationship between the delay vectors \( \mathbf{p}, \mathbf{q}, \mathbf{r}, \mathbf{s} \) and the weight vector \( \mathbf{w} \).  
Each row \( A_i \) corresponds to \( w_i \) as follows:

\[
A = \begin{bmatrix}
A_0 \\
A_1 \\
\vdots \\
A_{64}
\end{bmatrix}, \quad \text{where}
\]

\subsubsection*{Row Definitions}
1. \textbf{Row \( A_0 \) (for \( w_0 \))}:
   \[
   A_0 = \begin{bmatrix}
   0.5 & \underbrace{0 \dots 0}_{63} & -0.5 & \underbrace{0 \dots 0}_{63} & 0.5 & \underbrace{0 \dots 0}_{63} & -0.5 & \underbrace{0 \dots 0}_{63}
   \end{bmatrix}
   \]
   This enforces:
   \[
   w_0 = 0.5p_0 - 0.5q_0 + 0.5r_0 - 0.5s_0.
   \]

2. \textbf{Rows \( A_i \) (for \( w_i \), \( i = 1, \dots, 63 \))}:
    \begin{equation*}
    \begin{aligned}
    A_i = & \begin{bmatrix}
    \underbrace{0 \dots 0}_{i-1} & 0.5 & \underbrace{0 \dots 0}_{63-i} & 
    \underbrace{0 \dots 0}_{i-1} & -0.5 & \underbrace{0 \dots 0}_{63-i} & 
    \underbrace{0 \dots 0}_{i-1} & 0.5 & \underbrace{0 \dots 0}_{63-i} & 
    \underbrace{0 \dots 0}_{i-1} & -0.5 & \underbrace{0 \dots 0}_{63-i} 
    \end{bmatrix} \\
    & + \begin{bmatrix}
    \underbrace{0 \dots 0}_{i-2} & 0.5 & \underbrace{0 \dots 0}_{64-i} & 
    \underbrace{0 \dots 0}_{i-2} & -0.5 & \underbrace{0 \dots 0}_{64-i} & 
    \underbrace{0 \dots 0}_{i-2} & -0.5 & \underbrace{0 \dots 0}_{64-i} & 
    \underbrace{0 \dots 0}_{i-2} & 0.5 & \underbrace{0 \dots 0}_{64-i}
    \end{bmatrix}.
    \end{aligned}
    \end{equation*}
    % \textbf{Rows \( A_i \) (for \( w_i \), \( i = 1, \dots, 63 \))}:
    % \begin{align*}
    % A_i = & 
    % \begin{bmatrix}
    % \underbrace{0 \dots 0}_{i-1} & 0.5 & \underbrace{0 \dots 0}_{63-i} &
    % \underbrace{0 \dots 0}_{i-1} & -0.5 & \underbrace{0 \dots 0}_{63-i} &
    % \underbrace{0 \dots 0}_{i-1} & 0.5 & \underbrace{0 \dots 0}_{63-i} &
    % \underbrace{0 \dots 0}_{i-1} & -0.5 & \underbrace{0 \dots 0}_{63-i} 
    % \end{bmatrix} \\
    % & + 
    % \begin{bmatrix}
    % \underbrace{0 \dots 0}_{i-2} & 0.5 & \underbrace{0 \dots 0}_{64-i} &
    % \underbrace{0 \dots 0}_{i-2} & -0.5 & \underbrace{0 \dots 0}_{64-i} &
    % \underbrace{0 \dots 0}_{i-2} & -0.5 & \underbrace{0 \dots 0}_{64-i} &
    % \underbrace{0 \dots 0}_{i-2} & 0.5 & \underbrace{0 \dots 0}_{64-i}
    % \end{bmatrix}.
    % \end{align*}
   %  \textbf{Rows \( A_i \) (for \( w_i \), \( i = 1, \dots, 63 \))}:
   % \[
   % A_i = 
   % \begin{bmatrix}
   %     \underbrace{0 \dots 0}_{i-1} & 0.5 & \underbrace{0 \dots 0}_{63-i} &
   %     \underbrace{0 \dots 0}_{i-1} & -0.5 & \underbrace{0 \dots 0}_{63-i} &
   %     \underbrace{0 \dots 0}_{i-1} & 0.5 & \underbrace{0 \dots 0}_{63-i} &
   %     \underbrace{0 \dots 0}_{i-1} & -0.5 & \underbrace{0 \dots 0}_{63-i} 
   % \end{bmatrix}
   % \]
   % \[
   % + 
   % \begin{bmatrix}
   %     \underbrace{0 \dots 0}_{i-2} & 0.5 & \underbrace{0 \dots 0}_{64-i} &
   %     \underbrace{0 \dots 0}_{i-2} & -0.5 & \underbrace{0 \dots 0}_{64-i} &
   %     \underbrace{0 \dots 0}_{i-2} & -0.5 & \underbrace{0 \dots 0}_{64-i} &
   %     \underbrace{0 \dots 0}_{i-2} & 0.5 & \underbrace{0 \dots 0}_{64-i}
   % \end{bmatrix}.
   % \]
   This encodes:
   \[
   w_i = \frac{p_i - q_i + r_i - s_i}{2} + \frac{p_{i-1} - q_{i-1} - r_{i-1} + s_{i-1}}{2}.
   \]

3. \textbf{Row \( A_{64} \) (for the bias \( b \))}:
   \[
   A_{64} = \begin{bmatrix}
   \underbrace{0 \dots 0}_{63} & 0.5 & \underbrace{0 \dots 0}_{63} & -0.5 & \underbrace{0 \dots 0}_{63} & -0.5 & \underbrace{0 \dots 0}_{63} & 0.5
   \end{bmatrix}
   \]
   This enforces:
   \[
   b = \frac{p_{63} - q_{63} - r_{63} + s_{63}}{2}.
   \]

\subsubsection*{Matrix Visualization}
\[
A = \begin{bmatrix}
A_0 \\
A_1 \\
\vdots \\
A_{64}
\end{bmatrix} =
\begin{bmatrix}
0.5 & \dots & -0.5 & \dots & 0.5 & \dots & -0.5 & \dots \\
0.5 & \dots & -0.5 & \dots & 0.5 & \dots & -0.5 & \dots \\
\vdots & \ddots & \vdots & \ddots & \vdots & \ddots & \vdots & \ddots \\
0 & \dots & 0.5 & \dots & -0.5 & \dots & -0.5 & \dots & 0.5
\end{bmatrix}_{65 \times 256}
\]

\section{Problem 1.1 – Part 7: Comparison of Different Linear Classifiers}

\textbf{Objective:} To evaluate different linear classifier performance with different sets of hyperparameters.In this experiment, we evaluated three linear classification methods—LinearSVC, LogisticRegression,, and RidgeClassifier—to solve Problem 1.1.

\subsection*{Step 1: Hyperparameters Studied}

We systematically varied the following hyperparameters:

\begin{itemize}
    \item \textbf{Loss Function (LinearSVC)}: \texttt{hinge} vs \texttt{squared\_hinge}
    
    \item \textbf{Regularization Strength (\texttt{C})}:
    \begin{itemize}
        \item Low: \texttt{0.01}
        \item Medium: \texttt{0.1}
        \item High: \texttt{10}
    \end{itemize}
    
    \item \textbf{Tolerance for Convergence (\texttt{tol})}:
    \begin{itemize}
        \item High: \texttt{1e1}
        \item Medium: \texttt{1e-1}
        \item Low: \texttt{1e-3}
    \end{itemize}
    
    \item \textbf{Penalty Type}: \texttt{l1} vs \texttt{l2} (where supported)
\end{itemize}
For Logistic Regression with \texttt{l2} and \texttt{l1} penalty, we used the \textbf{saga} solver.
\subsection{Step 2: Comparing Linear SVC v/s Logistic Regression}
\subsubsection{For C=0.01 and l2 penalty and 'hinge' loss}
\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
    \centering
    \begin{tikzpicture}
    \begin{axis}[
        width=\linewidth,
        height=5cm,
        title={Accuracy vs Tolerance},
        grid=major,
        legend style={at={(0.5,-0.2)}, anchor=north, legend columns=2},
        yticklabel style={/pgf/number format/fixed},
        xtick=data,
        symbolic x coords={1e-3, 1e-1, 1e1},
        ymin=0.7, ymax=1.0
    ]
    \addplot+[mark=*, thick, blue] coordinates {
        (1e-3, 0.8194)
        (1e-1, 0.8194)
        (1e1, 0.8637)
    };
    \addlegendentry{LinearSVC}

    \addplot+[mark=triangle*, thick, red] coordinates {
        (1e-3, 0.7850)
        (1e-1, 0.8135)
        (1e1, 0.8269)
    };
    \addlegendentry{LogisticRegression}
    \end{axis}
    \end{tikzpicture}
\end{minipage}%
\hfill
\begin{minipage}{0.37\textwidth}
    \centering
    \caption{Linear SVC}
    \begin{tabular}{|c|c|c|}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 0.9990 & 0.2233  \\
        $1e^{-1}$ & 0.9006 & 0.2186  \\
        $1e^{1}$  & 0.9168 & 0.2108  \\
        \hline
    \end{tabular}
    \vspace{0em}

    \caption{Logistic Regression}
    \begin{tabular}{|c|c|c|c}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 1.4879 & 0.2421 \\
        $1e^{-1}$ & 1.1453 & 0.3348 \\
        $1e^{1}$  & 0.8757 & 0.2091 \\
        \hline
    \end{tabular}
\end{minipage}
\caption{Accuracy vs Tolerance and corresponding values}
\end{figure}


\subsubsection{For C=0.1 and l2 penalty and 'hinge' loss}
\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
    \centering
    \begin{tikzpicture}
    \begin{axis}[
        width=\linewidth,
        height=5cm,
        title={Accuracy vs Tolerance},
        grid=major,
        legend style={at={(0.5,-0.2)}, anchor=north, legend columns=2},
        yticklabel style={/pgf/number format/fixed},
        xtick=data,
        symbolic x coords={1e-3, 1e-1, 1e1},
        ymin=0.8, ymax=1.0
    ]
    \addplot+[mark=*, thick, blue] coordinates {
        (1e-3, 0.9513)
        (1e-1, 0.9513)
        (1e1, 0.8713)
    };
    \addlegendentry{LinearSVC}

    \addplot+[mark=triangle*, thick, red] coordinates {
        (1e-3, 0.9025)
        (1e-1, 0.8931)
        (1e1, 0.8606)
    };
    \addlegendentry{LogisticRegression}
    \end{axis}
    \end{tikzpicture}
\end{minipage}%
\hfill
\begin{minipage}{0.37\textwidth}
    \centering
    \caption{Linear SVC}
    \begin{tabular}{|c|c|c|}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 1.1367 & 0.2487  \\
        $1e^{-1}$ & 0.9884 & 0.2414  \\
        $1e^{1}$  & 0.8952 & 0.2206  \\
        \hline
    \end{tabular}
    \vspace{0em}

    \caption{Logistic Regression}
    \begin{tabular}{|c|c|c|c}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 1.2876 & 0.2370 \\
        $1e^{-1}$ & 1.0605 & 0.2957 \\
        $1e^{1}$  & 1.1181 & 0.2207  \\
        \hline
    \end{tabular}
\end{minipage}
\caption{Accuracy vs Tolerance and corresponding values}
\end{figure}

\subsubsection{For C=10 and l2 penalty and 'hinge' loss}
\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
    \centering
    \begin{tikzpicture}
    \begin{axis}[
        width=\linewidth,
        height=5cm,
        title={Accuracy vs Tolerance},
        grid=major,
        legend style={at={(0.5,-0.2)}, anchor=north, legend columns=2},
        yticklabel style={/pgf/number format/fixed},
        xtick=data,
        symbolic x coords={1e-3, 1e-1, 1e1},
        ymin=0.8, ymax=1.0
    ]
    \addplot+[mark=*, thick, blue] coordinates {
        (1e-3, 1)
        (1e-1, 1)
        (1e1, 0.8669)
    };
    \addlegendentry{LinearSVC}

    \addplot+[mark=triangle*, thick, red] coordinates {
        (1e-3, 1)
        (1e-1, 0.9556)
        (1e1, 0.8713)
    };
    \addlegendentry{LogisticRegression}
    \end{axis}
    \end{tikzpicture}
\end{minipage}%
\hfill
\begin{minipage}{0.37\textwidth}
    \centering
    \caption{Linear SVC}
    \begin{tabular}{|c|c|c|}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 1.8284 & 0.2845  \\
        $1e^{-1}$ & \textbf{1.2835} & \textbf{0.2520}  \\
        $1e^{1}$  & 0.9588 & 0.2252  \\
        \hline
    \end{tabular}
    \vspace{0em}

    \caption{Logistic Regression}
    \begin{tabular}{|c|c|c|c}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & \textbf{3.7004} & \textbf{0.2359 }\\
        $1e^{-1}$ & 1.1008 & 0.2588 \\
        $1e^{1}$  & 0.8670 & 0.2084 \\
        \hline
    \end{tabular}
\end{minipage}
\caption{Accuracy vs Tolerance and corresponding values}
\end{figure}

\subsubsection{For C=0.01 and $L_{1}$ penalty and 'squared\_hinge' loss}
\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
    \centering
    \begin{tikzpicture}
    \begin{axis}[
        width=\linewidth,
        height=5cm,
        title={Accuracy vs Tolerance},
        grid=major,
        legend style={at={(0.5,-0.2)}, anchor=north, legend columns=2},
        yticklabel style={/pgf/number format/fixed},
        xtick=data,
        symbolic x coords={1e-3, 1e-1, 1e1},
        ymin=0.6, ymax=1.0
    ]
    \addplot+[mark=*, thick, blue] coordinates {
        (1e-3, 0.8275)
        (1e-1, 0.8219)
        (1e1, 0.7269)
    };
    \addlegendentry{LinearSVC}

    \addplot+[mark=triangle*, thick, red] coordinates {
        (1e-3, 0.6950)
        (1e-1, 0.6981)
        (1e1, 0.7306)
    };
    \addlegendentry{LogisticRegression}
    \end{axis}
    \end{tikzpicture}
\end{minipage}%
\hfill
\begin{minipage}{0.37\textwidth}
    \centering
    \caption{Linear SVC}
    \begin{tabular}{|c|c|c|}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 1.3823 & 0.2900  \\
        $1e^{-1}$ & 0.9232 & 0.2238  \\
        $1e^{1}$  & 1.0871 & 0.2475  \\
        \hline
    \end{tabular}
    \vspace{0em}

    \caption{Logistic Regression}
    \begin{tabular}{|c|c|c|c}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 1.1364 & 0.2382 \\
        $1e^{-1}$ & 1.2825 & 0.3266\\
        $1e^{1}$  & 1.0746 & 0.2170\\
        \hline
    \end{tabular}
\end{minipage}
\caption{Accuracy vs Tolerance and corresponding values}
\end{figure}
\subsubsection{For C=0.1 and $L_{1}$ penalty and 'squared\_hinge' loss}
\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
    \centering
    \begin{tikzpicture}
    \begin{axis}[
        width=\linewidth,
        height=5cm,
        title={Accuracy vs Tolerance},
        grid=major,
        legend style={at={(0.5,-0.2)}, anchor=north, legend columns=2},
        yticklabel style={/pgf/number format/fixed},
        xtick=data,
        symbolic x coords={1e-3, 1e-1, 1e1},
        ymin=0.7, ymax=1.0
    ]
    \addplot+[mark=*, thick, blue] coordinates {
        (1e-3, 0.9938)
        (1e-1, 0.9744)
        (1e1, 0.7450)
    };
    \addlegendentry{LinearSVC}

    \addplot+[mark=triangle*, thick, red] coordinates {
        (1e-3, 0.9594)
        (1e-1, 0.9069)
        (1e1, 0.8744)
    };
    \addlegendentry{LogisticRegression}
    \end{axis}
    \end{tikzpicture}
\end{minipage}%
\hfill
\begin{minipage}{0.37\textwidth}
    \centering
    \caption{Linear SVC}
    \begin{tabular}{|c|c|c|}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 5.6956 & 0.2694  \\
        $1e^{-1}$ & 1.2255 & 0.3309 \\
        $1e^{1}$  & 0.9425 & 0.2063  \\
        \hline
    \end{tabular}
    \vspace{0em}

    \caption{Logistic Regression}
    \begin{tabular}{|c|c|c|c}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 2.0561 & 0.2157 \\
        $1e^{-1}$ & 1.3647 & 0.2862 \\
        $1e^{1}$  & 1.4318 & 0.2720\\
        \hline
    \end{tabular}
\end{minipage}
\caption{Accuracy vs Tolerance and corresponding values}
\end{figure}


\subsubsection{For C=10 and $L_{1}$ penalty and 'squared\_hinge' loss}
\begin{figure}[H]
\centering
\begin{minipage}{0.55\textwidth}
    \centering
    \begin{tikzpicture}
    \begin{axis}[
        width=\linewidth,
        height=5cm,
        title={Accuracy vs Tolerance},
        grid=major,
        legend style={at={(0.5,-0.2)}, anchor=north, legend columns=2},
        yticklabel style={/pgf/number format/fixed},
        xtick=data,
        symbolic x coords={1e-3, 1e-1, 1e1},
        ymin=0.7, ymax=1.0
    ]
    \addplot+[mark=*, thick, blue] coordinates {
        (1e-3, 1)
        (1e-1, 0.9825)
        (1e1, 0.7450)
    };
    \addlegendentry{LinearSVC}

    \addplot+[mark=triangle*, thick, red] coordinates {
        (1e-3, 1)
        (1e-1, 0.9556)
        (1e1, 0.8713)
    };
    \addlegendentry{LogisticRegression}
    \end{axis}
    \end{tikzpicture}
\end{minipage}%
\hfill
\begin{minipage}{0.37\textwidth}
    \centering
    \caption{Linear SVC}
    \begin{tabular}{|c|c|c|}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 7.3746 & 0.2509  \\
        $1e^{-1}$ & 1.1274 & 0.2260  \\
        $1e^{1}$  & 1.0674 & 0.2475  \\
        \hline
    \end{tabular}
    \vspace{0em}
 
    \caption{Logistic Regression}
    \begin{tabular}{|c|c|c|c}
        \hline
        Tolerance & Train Time(s) & Map Time(s) \\
        \hline
        $1e^{-3}$ & 6.5858 & 0.2184\\
        $1e^{-1}$ & 1.1530 & 0.2494 \\
        $1e^{1}$  & 0.9084 & 0.2214\\
        \hline
    \end{tabular}
\end{minipage}
\caption{Accuracy vs Tolerance and corresponding values}
\end{figure}

\subsection{Step 3: Evaluation on Ridge Regression}
We also evaluated the dataset using Ridge Regression, varying different ${\alpha}$ and tolerance = 0.01, as varying the tolerance did not improve the accuracy, even though low tolerance yielded lower train and map time.
\begin{table}[H]
\centering

\caption{RidgeClassifier results}
\begin{tabular}{|c|c|c|c|}
\hline
\textbf{${\alpha}$} & \textbf{Accuracy} & \textbf{Train Time} & \textbf{Map Time} \\
\hline
1      & 0.8479 & 0.6088 & 0.2278 \\
10    & \textbf{0.8668} & \textbf{0.5369} & \textbf{0.2259}  \\
100    & 0.8500 & 0.4888 & 0.2174  \\
1000   & 0.7268 & 0.4796 & 0.2093  \\
10000  & 0.6850 & 0.5652 & 0.2460  \\
\hline
\end{tabular}
\end{table}
RidgeClassifier shows moderate accuracy (86.68\% ), and its performance declines with increasing alpha, indicating sensitivity to over-regularization.
\subsection{Step 4: Best parameters for Models}
From the observation made, we have tabulated the best parameters for each model that achieve the best accuracy in the least training time possible.
\begin{table}[H]
\centering
\renewcommand{\arraystretch}{1.4}
\caption{Classifier Performance Comparison}
\resizebox{1\textwidth}{!}{%
\begin{tabular}{|l|c|c|c|c|l|}
\hline
\textbf{Classifier} & \textbf{Accuracy} & \textbf{Train Time (s)} & \textbf{Map Time (s)} & \textbf{Model Size} & \textbf{Best Param} \\
\hline
RidgeClassifier & 0.8668 & 0.5369 & 0.2259 & 105 & $\alpha=10$, tol=$10^{-4}$ \\
LogisticRegression & 1 & 3.7004 & 0.2359 & 105 & C=10, penalty=L2,tol=$10^{-3}$ \\
LinearSVC & 1 & 1.2835 & 0.2520 & 105 & C=10, penalty=L2,tol=$10^{-1}$\\
\hline
\end{tabular}%
}
\end{table}
\subsection{Conclusion}
Logistic regression and LinearSVC achieve perfect accuracy (1.0). However, when considering additional performance metrics such as training time and inference (mapping) time, LinearSVC emerges as the most efficient model. It also generally performs better than Logistic Regression over various hyperparameters.
\newline
Our best model is \textbf{LinearSVC} with the hyperparameters: \textbf{$C = 10$, \texttt{penalty} = L2, and $\texttt{tol} = 10^{-1}$}. It achieves a perfect \textbf{accuracy of 1.0} with the lowest training time of \textbf{ 1.2835 seconds} among all models with perfect accuracy, making it the most optimal choice in terms of both performance and computational efficiency.

\end{document}
