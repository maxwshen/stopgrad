# Paper website copy

Edit the text under any `##` heading, then run `python3 docs/build.py` from the repository root. Each heading names a place in the page. Paragraphs, **bold**, *italics*, links, and inline MathJax (`\(...\)`) are supported. Equations, layout, colors, author names, and links live in `template.html` or `style.css`.

## hero_title
How I learned to stop worrying and love *StopGrads*

## hero_subtitle
Stationarity, convergence, and a case study on flow map learning

## intro_heading
Stop gradients change<br>*the rules of optimization.*

## intro_lead
A stop gradient treats part of a computation as fixed during differentiation. It is simple to write down, but stopgrads can create Escher-like optimization landscapes that raise important questions about training behavior.

## intro_body
Stopgrad objectives appear in reinforcement learning, self-supervised representation learning, and flow map training. Their updates need not follow the gradient of any scalar objective, so familiar intuitions about descending a loss do not always apply.

## escher_alt
M. C. Escher’s Relativity, showing an impossible space of interlocking staircases.

## escher_caption
Following a local update direction need not lead downhill. *Relativity*, M. C. Escher.

## question_one
Where do updates stop?

## question_one_detail
Are those fixed points the solutions we want?

## question_two
Do updates get there?

## question_two_detail
Does optimization converge to a fixed point?

## questions_context
These questions are well understood for traditional gradient-based objectives. For stopgrad objectives, the usual tools may not apply, so both fixed points and convergence require new analysis.

## example_heading
A target that refers back to the model.

## example_intro
MeanFlow is a generative modeling objective that regresses a model \(f\) against a target involving derivatives of the same model. Its forward-time objective is

## example_note
Here \(x_t\) is a sample at physical time \(t\), \(\dot{x}_t\) its sample velocity, and \(\operatorname{sg}\) stops differentiation through the bracketed term. We show that the true flow map is the unique stationary point of this objective.

## principle_heading
A regression principle<br>*for fixed points.*

## principle_intro
We identify a common structure in stopgrad objectives: a model regresses against a target that can itself depend on the model.

## principle_setup
For an affine-in-label target \(T[f,y]\), consider

## principle_result
Under the paper’s regularity assumptions, updates stop exactly when the model is a fixed point of the mean target:

## principle_note
A fixed-point characterization does not by itself guarantee uniqueness or convergence. The paper establishes uniqueness for the flow map objectives considered.

## design_heading
Better stopgrad placement.

## design_body
We use the principle to design slim Eulerian and Lagrangian self-distillation objectives with a characterized unique stationary point. Their stopgrad placement avoids second-order derivatives, reducing training memory while matching or improving FID in our experiments.

## convergence_heading
Convergence, via<br>*a moving hand-off.*

## convergence_intro
Before this work, convergence of these stopgrad flow map objectives was not established. To our knowledge, we give the first convergence proof for MeanFlow, improved MeanFlow, and our slim self-distillation objectives in this setting: functional semi-gradient flow has a closed-form solution composing the initial and true flow maps.

## convergence_caption
As optimization time \(\tau\) increases, the interval handled by the initial model shrinks and \(F_\tau\) approaches the true flow map \(F^*\).

## handoff_heading
Two clocks, one composition.

## handoff_intro
Move optimization time \(\tau\). The bar represents physical time from \(t\) to \(u\).

## convergence_caveat
The result is for functional semi-gradient flow under the paper’s regularity conditions. Improved MeanFlow and the slim self-distillation objectives additionally assume perfect flow-matching pretraining; the MeanFlow result does not.

## citation_heading
Read the full story.

## citation_intro
Details, assumptions, proofs, and experiments are in the paper.
