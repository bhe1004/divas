# Joint-level (C-space) Diffeomorphic Dynamical System

이 문서는 관절 공간(C-space)에서 동역학 시스템(DS)을 어떻게 구성하고, 이를
diffeomorphic transform으로 어떻게 변형해 **새로운 목표 관절 자세**로 수렴시키는지를
수식과 함께 설명한다. 논문 *Diffeomorphic Transforms for Generalised Imitation
Learning* (Zhi et al., 2022)의 eq.(1) 자연 그래디언트(natural gradient) 구성을 3D
태스크 공간이 아닌 7D 관절 공간에 그대로 적용한 것이다.

관련 구현:
- 기저 DS: [`dt_algo/basic_ds/linear_ds.py`](../basic_ds/linear_ds.py) `LinearPointAttractorDS`
- 변형(diffeomorphism): [`goal_diffeomorphism.py`](goal_diffeomorphism.py) `FlowGoalDiffeomorphism`
- 유한 튜브 변형: [`finite_tube_diffeomorphism.py`](finite_tube_diffeomorphism.py) `FiniteTubeGoalDiffeomorphism`
- 풀백 DS: [`goal_diffeomorphism.py`](goal_diffeomorphism.py) `PullbackGoalDiffeomorphicDS`
- 제어 루프: [`franka_env/control/pinocchio_stabilizer.py`](../../franka_env/control/pinocchio_stabilizer.py) `_track_joint_ds_target`

표기: 관절 구성 $q \in \mathcal{Q} \subset \mathbb{R}^{d_q}$, $d_q = 7$ (Franka FR3 7-DOF).
$q^*_{\text{base}}$는 기저 DS의 평형점, $q^*_{\text{target}}$는 변형 후의 목표 자세.

---

## 1. 기저 관절 공간 DS

태스크 공간의 EE 속도가 아니라 **관절 속도** $\dot q$ 를 직접 내는 시간 불변(time-invariant)
1차 시스템을 정의한다. 가장 단순한 전역 안정 점 흡인자(point attractor)를 기저로 쓴다:

$$
\dot q \;=\; f(q) \;=\; \lambda\,(q^* - q), \qquad \lambda > 0 .
$$

- 평형점은 $f(q^*) = 0 \Rightarrow q = q^*$ 로 유일하다.
- Lyapunov 함수 $V(q) = \tfrac{1}{2}\lVert q - q^* \rVert^2$ 에 대해

$$
\dot V = (q - q^*)^\top \dot q = -\lambda \lVert q - q^* \rVert^2 < 0 \quad (q \ne q^*),
$$

즉 **전역 점근 안정(globally asymptotically stable)** 하다. 이는 논문 §3의 안정성 정의를
만족한다. 코드에서 `LinearPointAttractorDS.velocity`가 $\lambda(q^*-q)$ 를, `lyapunov`가
$V$ 를 구현한다. 차원 무관(dimension-agnostic)하게 작성되어 $d_q=7$ 에서 수정 없이 동작한다.

> 논문 eq.(1)의 유클리드 기저 시스템 $\dot z = -\nabla_z \Phi(z)$ 와의 대응:
> 잠재함수 $\Phi(z) = \tfrac{\lambda}{2}\lVert z - q^* \rVert^2$ 로 두면
> $-\nabla_z\Phi = \lambda(q^* - z)$ 가 되어 위 기저 DS와 정확히 일치한다.

실제 흡인 목표는 $q^*_{\text{base}}$ 이며, 변형 단계에서 이 흡인자를
$q^*_{\text{target}}$ 로 "이동"시킨다.

---

## 2. 미소생성자(infinitesimal generator)의 흐름으로 만드는 diffeomorphism

논문 §4.2를 따른다. **Lipschitz 연속**인 벡터장(미소생성자) $V:\mathbb{R}^{d_q}\to\mathbb{R}^{d_q}$
의 흐름(flow) $\gamma(t,\cdot)$ 는 모든 $t$ 에 대해 diffeomorphism이며, 그 역은
$\gamma(-t,\cdot)$ 이다 (Picard–Lindelöf 유일성). 이를 이용해 변형

$$
\psi(q) \;:=\; \gamma(T, q) \;=\; q + \int_0^{T} V\big(\gamma(u,q)\big)\,\mathrm{d}u,
\qquad
\psi^{-1}(x) \;=\; \gamma(-T, x) \;=\; x + \int_{0}^{-T} V\big(\gamma(u,x)\big)\,\mathrm{d}u
$$

을 정의한다. 코드 `FlowGoalDiffeomorphism.forward / inverse` 가 이를 RK4 수치적분으로
구현한다.

### 2.1 목표 이동을 위한 가우시안 튜브 벡터장

목표 자세 $q^*_{\text{target}}$ 에서 기저 평형점 $q^*_{\text{base}}$ 로 향하는 직선을
중심선(centerline)으로 갖는 튜브형 벡터장을 설계한다. 변위와 방향을

$$
\Delta = q^*_{\text{base}} - q^*_{\text{target}}, \qquad
\hat d = \frac{\Delta}{\lVert\Delta\rVert}, \qquad
c = \frac{\lVert\Delta\rVert}{T}
$$

로 두고, 점 $q$ 의 중심선에 대한 수직 성분(perpendicular offset)을

$$
q_\perp(q) \;=\; (q - q^*_{\text{target}}) - \big[(q - q^*_{\text{target}})^\top \hat d\big]\,\hat d
$$

라 하면, 벡터장은

$$
\boxed{\,V(q) \;=\; c\,w(q)\,\hat d, \qquad
w(q) = \exp\!\Big(-\frac{\lVert q_\perp(q)\rVert^2}{r^2}\Big)\,}
$$

이다. 여기서 $r$ 은 튜브 폭(관절 공간이므로 단위는 **라디안**), $w(q)\in(0,1]$ 은
중심선에서 멀어질수록 매끄럽게 감소하는 가우시안 가중치다. $V$ 는 시그모이드/가우시안
합성이라 매끄럽고 Lipschitz 연속이므로 유효한 미소생성자다. 코드의 `vector_field`,
`_tube_weight`, `_perpendicular_offset` 가 이를 구현한다.

### 2.2 핵심 성질: $\psi(q^*_{\text{target}}) = q^*_{\text{base}}$

중심선 위 점들에서는 $q_\perp = 0 \Rightarrow w = 1$ 이므로 $V = c\,\hat d$ (상수)이다.
따라서 $q^*_{\text{target}}$ 에서 출발한 흐름은 중심선을 따라 상수 속도로 직진하여 시간 $T$
동안 거리 $cT = \lVert\Delta\rVert$ 만큼 이동한다:

$$
\psi(q^*_{\text{target}}) = q^*_{\text{target}} + \lVert\Delta\rVert\,\hat d
= q^*_{\text{target}} + \Delta = q^*_{\text{base}} .
$$

중심선 위에서 $V$ 가 상수이므로 RK4가 정확하여 이 등식은 기계 정밀도로 성립한다.
이 성질이 **변형된 DS의 평형점을 정확히 $q^*_{\text{target}}$ 로 이동**시키는 근거다.

### 2.2.1 유한 튜브 generator

`FlowGoalDiffeomorphism`은 $w(q)$가 수직 거리만 보므로 target-base 중심선과 평행한
무한 튜브 전체를 변형한다. `FiniteTubeGoalDiffeomorphism`은 같은 flow DT 구조를 유지하되

$$
w(q) = w_\perp(q)\,w_\parallel(s)
$$

로 바꾼다. 여기서 $s=(q-q^*_{\text{target}})^\top\hat d$ 이고,
$w_\parallel(s)=1$ for $0\le s\le \lVert\Delta\rVert$ 이며 segment 앞뒤에서는 Gaussian tail로
감쇠한다. 따라서 $\psi(q^*_{\text{target}})=q^*_{\text{base}}$ 성질은 유지하면서, segment 바깥
멀리 있는 관절 자세는 거의 변형하지 않는다. JSON에서는 `diffeomorphism_type`을
`"flow_tube"` 또는 `"finite_tube"`로 전환한다.

### 2.3 Jacobian (변분방정식)

풀백에는 $\psi$ 의 Jacobian $J_\psi$ 가 필요하다. 상태와 함께 변분방정식

$$
\frac{\mathrm{d}}{\mathrm{d}t}\Phi(t) = \frac{\partial V}{\partial q}\big(\gamma(t,q)\big)\,\Phi(t),
\qquad \Phi(0) = I, \qquad J_\psi(q) = \Phi(T)
$$

를 같은 RK4 적분으로 동시에 푼다. 벡터장의 Jacobian은 해석적으로

$$
\frac{\partial V}{\partial q} = c\,\hat d\,(\nabla w)^\top, \qquad
\nabla w = -\frac{2}{r^2}\,w\,q_\perp
$$

이며 (`vector_field_jacobian`), $\hat d \perp q_\perp$ 이므로
$\operatorname{tr}(\partial V/\partial q) = 0$ — 즉 **발산이 0(divergence-free)** 이라
흐름이 부피를 보존하고 $\det J_\psi \equiv 1$ 이다. 따라서 $J_\psi$ 는 항상 가역이며 풀백이
잘 정의된다.

코드: `FlowGoalDiffeomorphism.forward_and_jacobian` 가 상태와 $J_\psi$ 를 **한 번의 적분으로**
함께 반환한다.

---

## 3. 풀백(pullback): DS를 변형하기

논문의 규약을 따라 $\psi$ 는 **변형된 거동을 담은 다양체에서 기저 다양체로** 가는 사상이다.
즉 $\psi(q^*_{\text{target}}) = q^*_{\text{base}}$. 변형된 시스템은 기저 DS $f$ 를 $\psi$ 로
풀백하여 얻는다.

$x = \psi(q)$ 로 좌표를 바꾸면 $\dot x = J_\psi(q)\,\dot q$ 이므로

$$
\boxed{\;\dot q \;=\; f_\psi(q) \;=\; J_\psi(q)^{-1}\, f\big(\psi(q)\big)
\;=\; J_\psi(q)^{-1}\,\lambda\big(q^*_{\text{base}} - \psi(q)\big)\;}
$$

가 된다. 코드 `PullbackGoalDiffeomorphicDS.velocity`:

```python
x, jac = self.diffeomorphism.forward_and_jacobian(position)   # x = ψ(q), jac = J_ψ(q)
x_dot  = self.base_ds.velocity(x, self.base_goal)             # f(ψ(q)) = λ(q*_base − ψ(q))
return np.linalg.solve(jac, x_dot)                            # J_ψ⁻¹ f(ψ(q))
```

### 3.1 논문 eq.(1)(자연 그래디언트)과의 동치성

논문 eq.(1)은 리만 계량 $G(q) = J_\psi(q)^\top J_\psi(q)$ 에 대한 자연 그래디언트 시스템

$$
\dot q = -G(q)^{-1}\,\nabla_q \Phi\big(\psi(q)\big)
$$

이다. $\nabla_q \Phi(\psi(q)) = J_\psi^\top \nabla_x \Phi$ (연쇄법칙)이고 $J_\psi$ 가 정방·가역이므로

$$
-G^{-1}\nabla_q\Phi(\psi(q))
= -(J_\psi^\top J_\psi)^{-1} J_\psi^\top \nabla_x\Phi
= -J_\psi^{-1}\nabla_x\Phi
= J_\psi^{-1}\big(-\nabla_x\Phi\big)
= J_\psi^{-1} f(\psi(q)).
$$

즉 **본 구현의 풀백 $J_\psi^{-1} f(\psi(q))$ 는 논문 eq.(1)과 수학적으로 완전히 동일**하다
(기저가 그래디언트 흐름일 때). 구현은 이 동치 형태 중 더 간결한 쪽을 택한 것이다.

### 3.2 안정성 보존과 새 목표 수렴

논문 §3의 정리에 의해 기저 시스템이 전역 점근 안정이면 풀백된 자연 그래디언트 시스템도
전역 점근 안정이다. 평형점은 $\psi(q^*_{\text{target}}) = q^*_{\text{base}}$ 에서
$f(q^*_{\text{base}}) = 0$ 이므로

$$
f_\psi(q^*_{\text{target}}) = J_\psi^{-1}\cdot 0 = 0 .
$$

따라서 **변형된 DS는 $q^*_{\text{target}}$ 로 수렴**한다. Lyapunov 함수는 기저의 것을 끌어온

$$
V_\psi(q) = \tfrac{1}{2}\big\lVert \psi(q) - q^*_{\text{base}} \big\rVert^2,
\qquad
\dot V_\psi = \big(J_\psi^\top(\psi(q)-q^*_{\text{base}})\big)^\top \dot q
$$

이며 (`lyapunov`, `lyapunov_derivative`), 변형 후에도 안정성이 보존됨을 보장한다.

---

## 4. 제어 루프에서의 적분

태스크 공간 버전과 달리 **차분 역기구학(differential IK)이 필요 없다.** DS가 이미 관절
속도를 내므로, 레퍼런스를 직접 오일러 적분하고 관절 PD가 추종한다
(`_track_joint_ds_target`):

$$
\dot q = \operatorname{clip}_{\,\lVert\cdot\rVert \le v_{\max}}\big(f_\psi(q_{\text{ref}})\big),
\qquad
q_{\text{ref}} \leftarrow \operatorname{clip}_{[\,q_{\min},\,q_{\max}]}\big(q_{\text{ref}} + \Delta t\,\dot q\big),
$$

$$
\tau = K_p\,(q_{\text{ref}} - q) - K_d\,\dot q + g(q)\quad(\text{중력 보상 PD}).
$$

여기서 레퍼런스 $q_{\text{ref}}$ 는 **직전 명령값에서 누적**된다(측정값으로 리셋하지 않음).
이로써 $q_{\text{ref}}$ 가 DS 적분곡선을 그대로 따라가며 $q^*_{\text{target}}$ 로 수렴하고, PD가
이를 추종한다. 수렴 판정은 관절 공간에서 $\lVert q - q^*_{\text{target}} \rVert \le \epsilon_q$.

$v_{\max}$(rad/s)는 속도 포화, $r$(rad)은 튜브 폭으로, 둘 다 관절 공간 단위임에 유의한다
(`max_joint_speed`, `joint_warp_radius`).

---

## 5. 요약

| 단계 | 수식 | 코드 |
|---|---|---|
| 기저 DS | $\dot q = \lambda(q^*_{\text{base}} - q)$ | `LinearPointAttractorDS` |
| 미소생성자 | $V(q) = c\,w(q)\,\hat d$ | `FlowGoalDiffeomorphism.vector_field` |
| 변형 | $\psi(q) = \gamma(T,q),\ \psi(q^*_{\text{target}})=q^*_{\text{base}}$ | `forward / forward_and_jacobian` |
| 풀백 DS | $\dot q = J_\psi^{-1} f(\psi(q)) \equiv -G^{-1}\nabla_q\Phi(\psi(q))$ | `PullbackGoalDiffeomorphicDS.velocity` |
| 적분 | $q_{\text{ref}} \mathrel{+}= \Delta t\,\dot q$, PD 추종 | `_track_joint_ds_target` |

전체 알고리즘 레이어(`dt_algo/`)는 차원 무관하게 작성되어, 동일한 3D 태스크 공간 구현을
수정 없이 7D 관절 공간으로 들어 올린 것이다. 변형은 안정성을 보존하면서 흡인자를
$q^*_{\text{base}} \to q^*_{\text{target}}$ 로 매끄럽게 이동시킨다.
