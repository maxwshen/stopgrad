# Paper website copy

Edit the text under any `##` heading, then run `python3 docs/build.py` from the repository root. Each heading names a place in the page. Paragraphs, **bold**, *italics*, links, and inline MathJax (`\(...\)`) are supported. Equations, layout, colors, author names, and links live in `template.html` or `style.css`.

## hero_title
How I learned to stop worrying and love *StopGrads*

## hero_subtitle
Stationarity, convergence, and a case study on flow map learning

## intro_heading
Stop gradients change<br>*the rules of optimization.*

## intro_lead
A stop gradient blocks autodifferentiation. It is simple to write training objectives with stopgrads, but these can create Escher-like optimization landscapes that raise important questions about training behavior.

## intro_body
Stopgrad objectives appear in reinforcement learning, self-supervised representation learning, and flow map training. Their updates need not follow the gradient of any scalar objective, so familiar intuitions about descending a loss do not always apply.

## escher_alt
M. C. Escher’s Relativity, showing an impossible space of interlocking staircases.

## escher_caption
Stop-gradient objectives can create Escher-like optimization landscapes that shifts as you walk, with staircases looping forever. *Relativity*, M. C. Escher.

## question_one
Where do updates stop?

## question_one_detail
Are these fixed points the desired solution?

## question_two
Do updates ever get there?

## question_two_detail
Does optimization converge to a fixed point?

## questions_context
These questions are well understood for traditional gradient-based objectives, but not for stopgrad objectives.

## example_heading
MeanFlow example: a stop-gradient regression target.

## example_intro
MeanFlow is a generative modeling objective that regresses a model \(f\) against a target involving derivatives of the same model.

## example_note
Here \(x_t\) is a sample at physical time \(t\), \(\dot{x}_t\) its sample velocity, and \(\operatorname{sg}\) stops differentiation through the bracketed term.
We prove for the first time that the true flow map is MeanFlow's unique fixed point.
Interestingly, the stopgrad is necessary -- removing the stopgrad removes the true flow map as the unique fixed point.

## principle_heading
Stopgrad regression principle is a general template for characterizing fixed points and uniqueness.

## principle_intro
We identify a common structure in stopgrad objectives: a model regresses against a target that can itself depend on the model.

## principle_setup
For an affine-in-label target \(T[f,y]\), consider

## principle_result
Under the paper’s regularity assumptions, updates stop exactly when the model is a fixed point of the mean target:

## principle_note
<!-- A fixed-point characterization does not by itself guarantee uniqueness or convergence. The paper establishes uniqueness for the flow map objectives considered. -->
Before, fixed points needed to be characterized on a case-by-case basis for stopgrad objectives.
We contribute a general template that quickly characterizes fixed points and uniqueness.

## unification
Our stopgrad regression principle unifies stopgrad objectives in reinforcement learning, flow maps, and diffusion samplers.

## design_heading
Principled design of novel and efficient stopgrad objectives.

## design_body
We use the principle to design slim Eulerian and Lagrangian self-distillation objectives with a characterized unique stationary point. Their stopgrad placement avoids second-order derivatives, reducing training memory while matching or improving FID in our experiments.

## lsd_setup
The original and slim Lagrangian self-distillation (LSD) terms differ in where they place the stop gradient:

## lsd_note
Here \(F(t,u,x)=x+(u-t)f(t,u,x)\). Slim LSD also stops gradients through the time derivative. Both variants are combined with a flow-matching loss; the unique true-flow fixed point for slim LSD uses that term as well.

## convergence_heading
Convergence Proof for MeanFlow & other Flow Map Objectives, via<br>*a closed-form result.*

## convergence_intro
Before this work, convergence of these stopgrad flow map objectives was not established. To our knowledge, we give the first convergence proof for MeanFlow, improved MeanFlow, and our slim self-distillation objectives in this setting: functional semi-gradient flow has a closed-form solution composing the initial and true flow maps.

## convergence_caption
As optimization time \(\tau\) increases, the interval handled by the initial model shrinks and \(F_\tau\) approaches the true flow map \(F^*\).

## handoff_heading
The optimized flow map composes the initial and true flow maps.

## handoff_intro
Move optimization time \(\tau\) to see the hand-off in flow matching physical time from \(t\) to \(u\).

## trajectory_heading
Follow a trajectory through the hand-off.

## trajectory_intro
Fix physical endpoints \(t=0\) and \(u=1\), and move optimization time \(\tau\). Each arrow shows a local velocity; the colored curve follows the corresponding flow.

## trajectory_note
This is a one-dimensional illustrative example. The two velocity fields define toy initial and true flow maps; the plotted trajectory is their closed-form composition, evaluated numerically. Optimization time moves the hand-off, while the horizontal axis remains physical time.

## convergence_caveat
The result is for functional semi-gradient flow under the paper’s regularity conditions. Improved MeanFlow and the slim self-distillation objectives additionally assume perfect flow-matching pretraining; the MeanFlow result does not.

## citation_heading
Read the full story.

## citation_intro
Details, assumptions, proofs, and experiments are in the paper.
