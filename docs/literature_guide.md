# Literature guide: ECoG joystick tracking, movement decoding, and online error correction

## Current project idea

The literature separates into two related research chains:

1. **Kinematic decoding:** neural activity -> cursor direction and velocity.
2. **Error and correction:** cursor-target error -> neural response -> corrective movement -> future error reduction.

The useful combined question for this dataset is:

> Does high-gamma activity improve prediction of future tracking-error reduction beyond what is already explained by current cursor-target error and cursor kinematics?

This formulation treats movement decoding as an important control. If high gamma only predicts the direction and speed of the current joystick movement, that is a kinematic signal. If it also predicts a later correction after current kinematics are controlled, it may contain information relevant to corrective control.

### Important terminology and dataset notes

- **High gamma is a frequency band, not a brain region.** In the source dataset, useful candidate bands include 70-100, 100-140, and 140-190 Hz.
- A sensible first analysis is **70-100 Hz**, because it was explicitly analyzed in the source paper and avoids the 120 and 180 Hz line-noise harmonics that can complicate the higher bands.
- The recordings were sampled at 1,000 Hz and hardware-filtered between 0.15 and 200 Hz, so high-gamma analysis is technically possible.
- Cursor-target distance is not automatically equivalent to a subjective "error." It can reflect ordinary pursuit lag, cutting inside the circular path, cursor saturation, and target phase.
- Direction, velocity, and error are mathematically related. A simple correlation between high gamma and error cannot distinguish error monitoring from faster corrective movement.
- The strongest test is incremental prediction on held-out time blocks: compare a behavior-only model with the same model plus neural activity.

## Final relevance ranking

This is the definitive descending order. "Closest" depends on which part of the question is emphasized, so the top papers have explicit roles:

| Rank | Paper | Why it has this position |
|---:|---|---|
| 1 | Schalk et al. (2007) | Exact dataset and overt continuous joystick tracking; mandatory source paper. |
| 2 | Wilson et al. (2019) | Closest human ECoG comparison for **continuous cursor error plus 70-100 Hz high gamma**, but control was through motor imagery rather than a physical joystick. |
| 3 | Milekovic et al. (2012) | Closest **overt physical joystick plus ECoG error** experiment; errors were experimentally induced. |
| 4 | Milekovic et al. (2013) | Continuous ECoG error detection with held-out data and small electrode subsets. |
| 5 | Aoki et al. (1999) | Very close overt joystick pursuit task with human ECoG gamma, although mainly 30-60 Hz. |
| 6 | Kessouri et al. (2026) | Freshest and closest continuous manual-tracking/theta-error paper; EEG rather than ECoG and no high-gamma analysis. |
| 7 | Wilken et al. (2023) | Very close overt joystick pursuit task; EEG theta/alpha/beta and continuous action monitoring. |
| 8 | Wang et al. (2012) | Overt joystick movement onset/direction encoded in ECoG high gamma. |
| 9 | Reddy et al. (2009) | Overt joystick direction decoded from ECoG high gamma. |
| 10 | Gunduz et al. (2016) | Overt delayed joystick movement; high gamma separates preparation and execution. |
| 11 | Sharma et al. (2009) | Overt ipsilateral joystick direction represented across ECoG frequencies, including high gamma. |
| 12 | Arrighi et al. (2016) | EEG theta and discrete visuomotor reaching error/correction. |
| 13 | Desmurget et al. (1999) | Posterior-parietal dynamic motor-error theory and causal TMS evidence for online correction. |
| 14 | Mutha et al. (2011) | Right-frontal lesion evidence for online correction versus left-parietal adaptation. |
| 15 | Chung et al. (2017) | Beta dynamics and accurate motor performance; important direction-of-effect caveat. |
| 16 | Tan et al. (2014) | Post-movement beta and discrete trial-to-trial motor-error evaluation. |
| 17 | Spooner and Wilson (2022) | MEG theta-gamma coupling during adaptive motor control. |
| 18 | Wang et al. (2017) | ECoG high gamma scales with overt movement speed and duration; essential confound paper. |
| 19 | Schalk et al. (2008) | ECoG BCI control using overt or imagined motor strategies; comparison only. |
| 20 | Willsey et al. (2022) | Modern non-human-primate intracortical velocity decoding; conceptual decoder background. |
| 21 | Pandarinath et al. (2017) | Human intracortical cursor BCI and communication significance; least direct methodologically. |

## Detailed annotations

The annotations below explain how each paper should and should not be used. Duplicate citations mentioned in the chat have been consolidated under the correct paper.

### Schalk et al. (2007) — Decoding two-dimensional movement trajectories using electrocorticographic signals in humans

Link: https://doi.org/10.1088/1741-2560/4/3/012

Full PDF: https://www.schalklab.org/sites/default/files/misc/Decoding%20two-dimensional%20movement%20trajectories%20using%20electrocorticographic%20signals%20in%20humans.pdf

- **Recording/task:** Human ECoG; the source study for the JoystickTrack dataset; participants physically tracked a moving target with a joystick.
- **What it studied:** Decoding cursor X/Y position, X/Y velocity, and movement direction using the local motor potential and spectral bands from 8 to 190 Hz.
- **Why it matters:** This is the mandatory starting paper. It establishes that movement kinematics and direction are present in these recordings and confirms that high-gamma features are available.
- **Important limitation/gap:** It did not ask whether neural activity encodes instantaneous cursor-target distance, overshoot, or future correction. The local motor potential was generally more informative than any single spectral band.
- **Use in our project:** Reproduce a small kinematic result as a validation/control, then test whether neural activity adds information about future error reduction.

### Milekovic et al. (2012) — Error-related electrocorticographic activity in humans during continuous movements

Link: https://doi.org/10.1088/1741-2560/9/2/026007

Full PDF: https://brainworks.biologie.uni-freiburg.de/2012/journal%20papers/milekovic-jneng-2012.pdf

- **Recording/task:** Human ECoG; participants physically used a joystick during continuous control of a virtual object.
- **What it studied:** Participants controlled a virtual spaceship; execution errors were created by reversing the joystick-to-spaceship mapping for 500 ms, and outcome errors were also examined. Both low- and high-frequency ECoG carried error-related information.
- **Why it matters:** This is the closest human ECoG precedent for combining continuous joystick movement with error-related activity.
- **Important limitation/gap:** Its errors were experimentally introduced and temporally identifiable. Our dataset contains naturally occurring tracking deviations without a known perturbation onset.
- **Use in our project:** It provides definitions and analysis ideas, but we should not assume natural distance fluctuations evoke the same response as an unexpected mapping reversal.

### Milekovic et al. (2013) — Detection of error-related neuronal responses recorded by electrocorticography in humans during continuous movements

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC3562340/

- **Recording/task:** Human ECoG; overt continuous joystick control; follow-up to the 2012 study.
- **What it studied:** Detection/classification of execution and outcome error events using low-frequency activity and high-frequency features of approximately 60-128 Hz or 60-200 Hz, depending on participant.
- **Why it matters:** It demonstrates that recent neural activity can identify continuous-control error events and gives realistic temporal tolerances for error detection.
- **Important limitation/gap:** It is primarily a detection study on externally defined error events, rather than an analysis of continuous natural tracking-error magnitude.
- **Use in our project:** Helpful for designing a held-out prediction analysis and deciding whether to predict correction events rather than merely correlate power with distance.

### Wang et al. (2012) — Decoding onset and direction of movements using ECoG signals in humans

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC3413946/

- **Recording/task:** Human ECoG; participants physically moved a joystick from the center toward one of eight targets.
- **What it studied:** Movement onset and direction using high gamma around 70-170 Hz and the local motor potential.
- **Why it matters:** Strong evidence that high gamma contains overt joystick direction and movement-onset information.
- **Important limitation/gap:** It used discrete center-out movements, not continuous pursuit tracking or naturally varying error.
- **Use in our project:** Supports the kinematic-control side of the analysis: high gamma may reflect the upcoming corrective movement rather than error evaluation itself.

### Reddy et al. (2009) — Decoding movement-related cortical potentials from electrocorticography

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC3686514/

PubMed: https://pubmed.ncbi.nlm.nih.gov/19569886/

- **Recording/task:** Human ECoG; participants physically moved a joystick in four cardinal directions and performed a trigger condition.
- **What it studied:** Theta, alpha, beta, gamma, and high gamma around movement; movement/rest and direction decoding.
- **Why it matters:** Direction could be decoded using high gamma, reinforcing that gamma is a strong movement-related feature during overt joystick use.
- **Important limitation/gap:** The movements were discrete and cued, and there was no continuous cursor-target error variable.
- **Use in our project:** Another reason to control movement direction and speed before interpreting high gamma as an error signal.

### Aoki et al. (1999) — Increased gamma-range activity in human sensorimotor cortex during performance of visuomotor tasks

Link: https://doi.org/10.1016/S1388-2457(98)00064-9

PubMed: https://pubmed.ncbi.nlm.nih.gov/10363776/

- **Recording/task:** Human ECoG; one task required physical joystick tracking of a moving visual target.
- **What it studied:** Task-related changes in sensorimotor gamma, especially approximately 30-60 Hz, across tracking and other manual visuomotor tasks.
- **Why it matters:** It is an unusually close match to the overt pursuit-tracking behavior in our dataset.
- **Important limitation/gap:** It emphasizes lower gamma rather than the modern 70-150 Hz high-gamma range, and it does not isolate error correction.
- **Use in our project:** Useful physiological precedent for gamma during tracking, but not evidence that gamma scales with tracking error.

### Wilken et al. (2023) — The neurophysiology of continuous action monitoring

Link: https://doi.org/10.1016/j.isci.2023.106939

Open-access article: https://pmc.ncbi.nlm.nih.gov/articles/PMC10275727/

- **Recording/task:** Human EEG; participants physically used a joystick to continuously track a moving target.
- **What it studied:** Theta, alpha, and beta dynamics during pursuit tracking. Alpha and beta were most relevant during the initial 500 ms of each trial, while theta involvement shifted across tracking.
- **Why it matters:** The behavioral paradigm is very close to ours and it directly frames tracking as continuous action monitoring.
- **Important limitation/gap:** It is scalp EEG, not ECoG, and does not provide a high-gamma result. Its "initial tracking period" means the first 500 ms of each trial, not early recording blocks.
- **Use in our project:** Strong background for theta/beta and for defining continuous tracking variables; it should not be used to predict early-versus-late block effects without additional justification.

### Gunduz et al. (2016) — Differential roles of high gamma and local motor potentials for movement preparation and execution

Link: https://doi.org/10.1080/2326263X.2016.1179087

- **Recording/task:** Human ECoG; delayed center-out joystick movements to eight possible targets.
- **What it studied:** High-gamma activity and local motor potentials during movement preparation and execution.
- **Why it matters:** Directionally specific high gamma was most prominent over sensorimotor cortex, whereas local motor potentials also involved prefrontal cortex.
- **Important limitation/gap:** It examines planned and executed direction rather than online pursuit error.
- **Use in our project:** Motivates comparing the timing and anatomical distribution of kinematic high gamma with any candidate correction-related activity.

### Wilson et al. (2019) — Cortical topography of error-related high-frequency potentials during erroneous control in a continuous-control brain-computer interface

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC6541115/

PubMed: https://pubmed.ncbi.nlm.nih.gov/31191218/

- **Recording/task:** Human ECoG; continuous one-dimensional BCI cursor control using imagined hand or tongue movement.
- **What it studied:** Error-related high-gamma power around 70-100 Hz when decoded cursor movement was incorrect. Local increases were reported roughly 100-500 ms after errors in motor, premotor, somatosensory, and parietal regions.
- **Why it matters:** It directly connects ECoG high gamma to errors during continuous cursor control.
- **Important limitation/gap:** Participants did not physically move a joystick; the cursor was controlled through motor imagery, and the error was a decoder/control error.
- **Use in our project:** A valuable comparison for the error-monitoring chain, but it cannot establish what high gamma means during overt joystick movement.

**Citation note:** The chat also listed this title under "Milekovic et al." That duplicate has been consolidated here: the correct first author is Nile R. Wilson.

### Sharma et al. (2009) — Ipsilateral directional encoding of joystick movements in human cortex

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC2929701/

- **Recording/task:** Human ECoG; physical center-out joystick movements using the hand ipsilateral to the implanted hemisphere.
- **What it studied:** Directional tuning across cortical locations and frequencies; prominent direction-related features included approximately 65-115 Hz.
- **Why it matters:** Shows that high-gamma directional information can appear even in cortex ipsilateral to the moving hand and can vary substantially by electrode and direction.
- **Important limitation/gap:** It is a center-out direction study, not a tracking-error study.
- **Use in our project:** Warns against relying only on a global median across electrodes, which could erase localized or direction-specific effects.

**Citation note:** This paper was referred to in the chat as "Wisneski et al. (2008/2010)." The linked article's correct citation is Sharma et al. (2009), DOI 10.1109/IEMBS.2009.5334559. The scientific note from the chat—real center-out joystick movement and broad spectral directional tuning—belongs to this article.

### Kessouri et al. (2026) — EEG theta dynamics for error processing during online movement control

Link: https://www.sciencedirect.com/science/article/pii/S0306452225012321

- **Recording/task:** High-density human EEG; 29 participants continuously tracked a moving target with their dominant right hand.
- **What it studied:** A repeated trajectory condition that could be learned and a random trajectory condition that maintained greater tracking errors. Theta was analyzed at 3-8 Hz, alpha at 8-12 Hz, and beta at 15-30 Hz.
- **Why it matters:** This is the freshest and one of the closest behavioral matches to our continuous error-processing question. Theta was higher when tracking-error demands were greater, with the strongest difference over contralateral sensorimotor electrodes; alpha and beta did not differ clearly between conditions.
- **Important limitation/gap:** It is EEG rather than ECoG and compares experimentally defined trajectory conditions. Higher theta in the random condition does not by itself prove that moment-to-moment theta scales with natural cursor-target distance. It also does not address high gamma.
- **Use in our project:** Strong motivation for theta as an error-demand signal and for comparing predictable versus unexpected/residual error. It should be read alongside the source dataset paper and the ECoG joystick/error studies rather than treated as direct evidence for our ECoG result.

**Publication-year note:** The journal issue is dated February 2026, while the DOI contains 2025 because the article was accepted/published online in late 2025. Calling it the 2026 paper is reasonable when referring to the issue year.

### Arrighi et al. (2016) — EEG theta dynamics within frontal and parietal cortices for error processing during reaching movements in a prism adaptation study

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC4786322/

- **Recording/task:** Human EEG; discrete prism-perturbed reaching movements.
- **What it studied:** Frontal and parietal theta dynamics related to visuomotor prediction errors and adaptation.
- **Why it matters:** It is the main basis for the hypothesis that theta should increase with sufficiently large movement errors.
- **Important limitation/gap:** The paper is from **2016, not 2026**. It used discrete reaches with perturbation/feedback events, not continuous joystick tracking, so its theta response may not transfer directly.
- **Use in our project:** Motivation for a theta-error hypothesis, preferably tested against unexpected or residual error rather than raw cursor-target distance alone.

### Chung et al. (2017) — Beta-band activity and connectivity in sensorimotor and parietal cortex are important for accurate motor performance

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC5183516/

- **Recording/task:** Human EEG; visually guided motor performance under manipulated visual feedback gain.
- **What it studied:** Relationships among motor error, beta desynchronization, and sensorimotor/parietal beta connectivity.
- **Why it matters:** It supports a relationship between beta-band dynamics and accurate motor performance.
- **Important limitation/gap:** Experimentally manipulated visual gain and discrete task structure differ from our natural continuous pursuit. It does not imply a simple simultaneous relationship of larger error with lower beta.
- **Use in our project:** Background for beta as a secondary analysis; interpret timing carefully and separate movement execution from later evaluation.

### Spooner and Wilson (2022) — Cortical theta-gamma coupling governs the adaptive control of motor commands

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC9631971/

- **Recording/task:** Human MEG; proactive/reactive cued finger tapping rather than joystick tracking.
- **What it studied:** Theta, gamma, and theta-gamma coupling during adaptive motor control, with movement kinematics held comparatively constant across cue conditions.
- **Why it matters:** Provides a conceptual bridge between an error/control-related theta process and a motor-execution-related gamma process.
- **Important limitation/gap:** It is MEG, uses finger tapping, and manipulates adaptive cueing rather than continuous cursor-target error.
- **Use in our project:** Motivates the possible sequence "error evaluation -> corrective motor command," but cross-frequency coupling would be an ambitious extension, not the first NMA analysis.

### Desmurget et al. (1999) — Role of the posterior parietal cortex in updating reaching movements to a visual target

Link: https://pubmed.ncbi.nlm.nih.gov/10448222/

- **Recording/task:** Human reaching with transcranial magnetic stimulation over posterior parietal cortex; the visual target could change during the movement.
- **What it studied:** Whether posterior parietal cortex maintains an estimate of current hand location and computes a dynamic motor error used to update an ongoing reach.
- **Why it matters:** It supplies a clear mechanistic interpretation of the cursor-target vector: parietal areas may compare desired target position with the current effector position to generate corrective commands.
- **Important limitation/gap:** It is a causal stimulation/reaching study, not ECoG, and it does not identify theta, beta, or gamma as the relevant signal.
- **Use in our project:** Strong conceptual background for decomposing the two-dimensional error vector and asking whether neural activity predicts a subsequent movement toward the target, rather than analyzing distance alone.

### Mutha et al. (2011) — Critical neural substrates for correcting unexpected trajectory errors and learning from them

Link: https://doi.org/10.1093/brain/awr275

- **Recording/task:** Lesion study in stroke patients and controls; reaching with altered visual feedback.
- **What it studied:** Dissociation between online correction and trial-to-trial adaptation. Right-frontal damage impaired online correction, while left-parietal damage impaired adaptation.
- **Why it matters:** Supports the idea that right-frontal cortex participates in correcting unexpected movement errors.
- **Important limitation/gap:** It is not an electrophysiology study and does not establish a theta-, beta-, or gamma-specific mechanism.
- **Use in our project:** Anatomical motivation, particularly for a participant with right-frontal coverage; not enough to claim localization from one participant.

### Wang et al. (2017) — Characterization of electrocorticogram high-gamma signal in response to varying upper-extremity movement velocity

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC6774632/

- **Recording/task:** Human high-density ECoG; overt pincer, elbow, and shoulder movements at different speeds and durations.
- **What it studied:** M1 high gamma around 80-160 Hz as a function of movement speed and duration.
- **Why it matters:** High-gamma amplitude and spatial recruitment increased with movement speed, demonstrating a major confound for an apparent high-gamma/error relationship.
- **Important limitation/gap:** No joystick tracking and no error variable.
- **Use in our project:** Strong justification for including cursor speed, acceleration, and movement duration/history as control predictors.

### Tan et al. (2014) — Dynamic neural correlates of motor error monitoring and adaptation during trial-to-trial learning

Link: https://doi.org/10.1523/JNEUROSCI.4739-13.2014

PubMed: https://pubmed.ncbi.nlm.nih.gov/24741058/

- **Recording/task:** Human EEG; visuomotor adaptation and trial-to-trial motor learning.
- **What it studied:** Dynamic relationships between movement error and post-movement beta activity.
- **Why it matters:** Helps distinguish beta during movement from post-movement beta involved in evaluating an internal model or updating behavior.
- **Important limitation/gap:** Discrete trial structure and post-movement evaluation do not map neatly onto continuous pursuit.
- **Use in our project:** A reason not to collapse all beta effects into one broad window or assume beta desynchronization and beta rebound mean the same thing.

### Schalk et al. (2008) — Two-dimensional movement control using electrocorticographic signals in humans

Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC2744037/

- **Recording/task:** Human ECoG BCI; two-dimensional center-out cursor control using overt or imagined motor tasks, depending on participant.
- **What it studied:** Online two-dimensional ECoG cursor control, frequently using high-gamma features above 70 Hz.
- **Why it matters:** Useful comparison between overt and imagined motor strategies and between physical movement decoding and BCI control.
- **Important limitation/gap:** This is not the same continuous physical joystick-tracking condition as the JoystickTrack dataset.
- **Use in our project:** Discussion/background only unless the group explicitly broadens the project to compare motor execution with BCI control.

### Willsey et al. (2022) — Real-time brain-machine interface in non-human primates achieves high-velocity prosthetic finger movements using a shallow feedforward neural-network decoder

Link: https://www.nature.com/articles/s41467-022-34452-w

- **Recording/task:** Intracortical Utah arrays in rhesus macaques; manipulandum and brain-controlled virtual finger movements.
- **What it studied:** Real-time velocity decoding using shallow neural networks compared with ReFIT Kalman filtering.
- **Why it matters:** Shows how movement direction, velocity, target information, and decoder correction can be combined in a modern closed-loop BMI.
- **Important limitation/gap:** Non-human primate intracortical spike-band power, virtual finger control, and nonlinear decoding are far removed from this small human ECoG dataset.
- **Use in our project:** Conceptual and methodological background. It is not a reason to use a neural network here; a simple held-out linear model is more appropriate for an NMA project.

### Pandarinath et al. (2017) — High-performance communication by people with paralysis using an intracortical brain-computer interface

Link: https://elifesciences.org/articles/18554

- **Recording/task:** Intracortical microelectrode arrays in three people with paralysis; brain-controlled point-and-click cursor typing.
- **What it studied:** High-performance two-dimensional cursor control and selection using a ReFIT Kalman filter and a state classifier.
- **Why it matters:** Demonstrates the practical importance of accurate direction/velocity decoding and error-resistant cursor control.
- **Important limitation/gap:** It is intracortical BCI cursor control, not ECoG, not overt joystick movement, and not an analysis of natural tracking-error signals.
- **Use in our project:** Broad BCI motivation and possible final-slide significance; low priority for the core literature review.

## Recommended minimum reading set

If the group has limited time, divide these six papers:

1. **Schalk et al. (2007):** exact dataset and kinematic decoding.
2. **Wilson et al. (2019):** closest high-gamma/error ECoG comparison, with the important motor-imagery caveat.
3. **Milekovic et al. (2012):** closest ECoG error study with overt continuous joystick control.
4. **Aoki et al. (1999):** overt joystick pursuit tracking and human ECoG gamma.
5. **Wang et al. (2012):** high-gamma direction and movement-onset decoding during overt joystick use.
6. **Kessouri et al. (2026):** freshest continuous manual-tracking/theta-error study, with the EEG caveat.

If more readers are available, assign **Wilken et al. (2023)** for continuous joystick action monitoring and **Arrighi et al. (2016)** for discrete theta/error correction.

## Questions for each reader

Each group member should record the following in the shared notes rather than only summarizing the abstract:

1. What exact research question and hypothesis did the paper test?
2. Did participants physically move a joystick, execute another movement, imagine movement, or use a BCI?
3. What was considered an "error," and was it natural or experimentally induced?
4. Which neural recording and frequency bands were analyzed?
5. What behavioral and movement variables were controlled?
6. What result can legitimately motivate our project, and what conclusion cannot be transferred to our dataset?
7. What analysis detail could we reuse with a simple, interpretable pipeline?

## Proposed synthesis for the project

### Primary hypothesis

After accounting for current cursor-target geometry and cursor kinematics, preceding high-gamma activity contains additional information about the magnitude of the upcoming corrective movement or the subsequent reduction in tracking error.

This hypothesis is falsified if adding high gamma does not improve held-out prediction over the behavior-only model.

### Secondary hypothesis

Theta power is more strongly related to unexpected or worsening error than to raw cursor-target distance.

This hypothesis is weakened if theta has no reliable held-out relationship with residual error, or if any apparent effect disappears after target phase, pursuit lag, and movement are controlled.

### Simplest analysis sequence

1. Plot cursor, target, raw distance, radial error, tangential error, velocity, and candidate high-gamma power.
2. Verify a known phenomenon: test whether high gamma relates to cursor speed or direction.
3. Define future correction, for example error distance at `t + lag` minus error distance at `t`.
4. Fit a behavior-only linear model using current error, error slope, target phase, cursor speed, acceleration, and direction.
5. Fit the same model plus preceding high-gamma features.
6. Compare held-out performance using complete tracking epochs or contiguous blocks as folds.
7. Use within-epoch circular shifts as an autocorrelation-preserving null control.
8. Treat channel selection as part of training only; never select the best channel on all data and then report its effect on the same samples.

The scientifically interesting outcome is not necessarily high prediction accuracy. The key comparison is whether neural activity adds reliable held-out information beyond behavior and whether that contribution is consistent enough to interpret.
