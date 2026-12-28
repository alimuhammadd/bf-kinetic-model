"""Presenter cheat sheet. Hidden: shown only with ?notes=1 (small panel on each page, closed until clicked)
or ?notes=phone (the whole sheet on one page, for a phone). Numbers are the ones the app shows."""
import html as _h

# page -> list of (title, what to click, what to say)
STEPS = {
 "Overview": [("Opening", "Stay on Overview.",
   ["Good morning, Professor Li.",
    "For this assignment I rebuilt the blast furnace model of Muchi, 1967, and the two papers of Yagi and Muchi, 1970, as one web application.",
    "It has three layers: a one-dimensional kinetic model, a two-dimensional ring model, and an AI surrogate trained on the 2D model.",
    "Everything you will see is computed by the model. The paper values are used only for comparison."]),
  ("+ Extra (10 min) · the furnace in 1 minute", "Point at the 3D furnace on Overview.",
   ["A blast furnace is a counter-current reactor. Ore, coke and limestone are charged at the top and move down; hot blast enters at the tuyeres and the gas moves up.",
    "On the way up, CO from the burning coke takes the oxygen out of the iron ore: hematite, then magnetite, then wustite, then iron.",
    "The papers I studied model exactly this exchange of heat and mass between the rising gas and the falling solids."])],
 "Equations": [
  ("Paper 1 · Muchi 1967", "Muchi 1967 is already selected (don't click it). Then click: Water-gas, limestone… → Indirect reduction by CO, R1 → Raceway.",
   ["The assignment asks us to understand three papers, so let me first show what each one contributes.",
    "Muchi, 1967, is the foundation. The furnace is one-dimensional and steady: for every thin slice, mass and heat in, minus out, plus reaction, equals zero.",
    "Six reactions are included. Reduction by CO uses the unreacted shrinking core model, with three resistances in series: the gas film, diffusion through the product layer, and the chemical reaction.",
    "Gas enters at the bottom and solids at the top, so he guesses the top conditions, integrates downward, and corrects until the tuyere level matches."]),
  ("+ Extra (10 min) · read one row", "On R1, point at the paper excerpt on the right, then at the Python function column.",
   ["Each row of this table is one part of the model: what it is, the equation, which paper it comes from, and the Python function that computes it.",
    "For example, this is Muchi's rate of reduction by CO in the paper, and this is the function in my code that computes it. Every row is like that."]),
  ("Paper 2 · Yagi & Muchi 1970a", "Click Yagi & Muchi 1970a → Silica reduction → Solid heat capacity → Heat-transfer coefficient.",
   ["Yagi and Muchi, 1970a, improve this model in three ways.",
    "The water-gas shift becomes a rate instead of an equilibrium. Silica reduction is added, so silicon in the hot metal can be predicted. And the specific heat of the solids depends on temperature.",
    "They also compare two heat transfer equations, twelve and thirteen, in Table 2."]),
  ("Paper 3 · Yagi & Muchi 1970b", "Click Yagi & Muchi 1970b → Productivity.",
   ["Yagi and Muchi, 1970b, give the complete model: ten differential equations, eight reactions, and the effect of gas pressure on the rates.",
    "Then they use it as a tool: top pressure, ore size, blast, steam, oxygen and pre-reduction, plus how sensitive the results are to the uncertain parameters."])],
 "1D run": [
  ("Three stages", "Furnace A. Stage 1967 → Run, 1970a → Run, 1970b → Run.",
   ["In my app, each paper is one stage of the same model, so I run them one after another for furnace A with the same blast.",
    "Stage 1967: top gas 323 degrees, 94.9 percent of the ore reduced at the tuyeres.",
    "Stage 1970a, with the shift rate and silica: 302 degrees, 98.2 percent.",
    "Stage 1970b, with the pressure effect: 297 degrees, CO utilisation 0.579, 99.1 percent. So each paper is not only cited, it is in the code."]),
  ("Can 1 · inside the furnace", "Scroll to 'What is inside each zone'.",
   ["Now, what can this model do? First, it shows what is inside the furnace: the iron by phase, against depth.",
    "Near the top, hematite turns into magnetite quickly. Through the long thermal reserve zone the ore stays mostly magnetite and wustite.",
    "Iron appears only in the hot lower part, where solution loss makes the gas rich in CO again. Most of the reduction happens low in the furnace."]),
  ("Can 2 · oxygen 4 % (live)", "O₂ slider to 4 % → Run.",
   ["Now I run a case live: four percent oxygen enrichment, with the same charge.",
    "The flame temperature rises from 2377 to 2522 kelvin, the cohesive zone moves up by about half a metre, and the top gas becomes 12 degrees hotter."]),
  ("Can 3 · furnace size", "My furnace → Furnace size: belly 11 m, hearth 10 m → Run. Then Mode: Productivity → Run.",
   ["Third, the furnace size can be changed. Belly eleven metres, hearth ten metres. The blast grows with the hearth area, and the drawing updates.",
    "Top gas is now 304 degrees. In productivity mode this furnace makes 185 tonnes per hour, about 24 percent more than furnace A.",
    "With the same blast it would make almost nothing more, because production is set by the coke burned at the tuyeres."])],
 "Validation": [
  ("O₂ vs paper", "Yagi & Muchi 1970b → Oxygen.",
   ["Compared with Figure 9 of the 1970b paper, the direction is the same, but my response is smaller: plus nine percent production, against about eighteen in the paper."]),
  ("Honest gap · Table 2", "Yagi & Muchi 1970a → 'Why W_p is lower than in Table 2'.",
   ["Where the model differs from the papers, I say so. For Table 2 of the 1970a paper, my production rate is 137 tonnes per hour against 158.6.",
    "I tested six possible causes, and the clue points to heat exchange. I did not tune any parameter to hide it."])],
 "Balances": [("Can 4 · balances", "Flow: Mass → Carbon → Heat.",
   ["Every run is checked by its balances: mass in and out, then carbon, then heat.",
    "Oxygen and iron close within 0.1 percent, and in productivity mode carbon closes too. About two thirds of the heat goes to reducing the iron oxide."])],
 "Gas flow": [("+ Extra (10 min) · gas flow", "Open Gas flow.",
   ["In 2D the burden is charged in ore and coke layers. Coke layers are more open, so the gas prefers them.",
    "The gas flow through the layers is solved with an Ergun-type resistance, which is why more gas goes where the layers are more open, here near the wall."])],
 "2D furnace": [("2D", "Just show the rings.",
   ["Finally, the 2D model splits the furnace into six rings. The gas prefers the wall: top gas 330 degrees at the centre and 240 at the wall."])],
 "AI surrogate": [("AI + conclusion", "Just show the page.",
   ["An AI surrogate trained on 49 2D runs gives these answers in milliseconds.",
    "(10 min: move one slider live and read the new top gas from the screen; it changes immediately, without running the 2D model.)",
    "To conclude: the three papers are rebuilt and checked, and the model can show the inside of the furnace, test operation and furnace size, and check its own balances. Its limits are steady state and no hearth.",
    "I used an AI assistant for the programming; the equations and data come from the papers. Thank you, I am happy to take questions."])],
}
ORDER = [("Overview", 0), ("Overview", 1), ("Equations", 0), ("Equations", 1), ("Equations", 2), ("Equations", 3), ("1D run", 0), ("1D run", 1), ("1D run", 2),
         ("Validation", 0), ("1D run", 3), ("Balances", 0), ("Validation", 1), ("Gas flow", 0), ("2D furnace", 0), ("AI surrogate", 0)]

QA = [
 ("Why is your result different from the paper?", "The trends agree; the size differs. For Table 2 I get 137 vs 158.6 t/h. I tested six possible causes on the Validation page and the clue points to heat exchange. I show the gap instead of tuning it away."),
 ("What is solution loss?", "C + CO₂ → 2CO. It needs about 950 °C and much heat; it turns CO₂ back into CO, so the gas can reduce again, but it costs coke."),
 ("What is the thermal reserve zone?", "The middle of the shaft where gas and solids have almost the same temperature (about 900–1000 °C), so little happens; the ore stays wustite there."),
 ("What is the cohesive zone?", "Where the ore softens and melts; below it only coke stays solid. Oxygen enrichment moves it up."),
 ("Why steady state? Why no hearth?", "The three papers are steady and stop at the tuyeres; I kept their scope. The hearth and transients are the next step."),
 ("Why f_s = 0.99, not 1?", "The 1970b paper uses f_s = 1. I use 0.99 as my practical criterion for 'fully reduced'; it is written on the Equations page."),
 ("How do you solve it?", "Same equations as Muchi, different numerical method. Muchi guessed the top gas and integrated down with Runge-Kutta-Gill. That is unstable for a counter-current furnace, so I solve the two-point problem: solids enter at the top, gas at the tuyeres, and I march a pseudo-transient with a stiff BDF solver until nothing changes. So the top gas is a result, not an input."),
 ("What did the AI do?", "Helped write the code. The equations, constants and data come from the papers; every result is computed by the model."),
]


def _e(s):
    return _h.escape(s)


def step_html(page, i):
    t, click, say = STEPS[page][i]
    return (f'<div class=cs-s><div class=cs-t>{_e(t)}</div><div class=cs-c>▶ {_e(click)}</div>'
            + "".join(f'<div class=cs-l>{_e(x)}</div>' for x in say) + '</div>')


CSS = ('<style>.cs-s{margin:0 0 14px}.cs-t{font-weight:700;color:#f08a24;font-size:15px}.cs-c{color:#7fb0ff;font-size:13px;margin:2px 0 4px}'
       '.cs-l{font-size:14px;line-height:1.45;margin:3px 0;color:#eee}.cs-q{font-weight:600;color:#f08a24;margin-top:10px;font-size:14px}'
       '.cs-a{font-size:13.5px;color:#ddd;line-height:1.45}'
       '#cs-box{position:fixed;left:14px;bottom:14px;z-index:99999;max-width:460px;background:rgba(20,16,14,.96);border:1px solid #f08a24;'
       'border-radius:8px;padding:6px 12px;max-height:72vh;overflow:auto;box-shadow:0 4px 20px rgba(0,0,0,.5)}'
       '#cs-box summary{cursor:pointer;color:#f08a24;font-weight:700;font-size:13px;list-style:none}</style>')


def overlay(page):
    """Small panel, closed until clicked: the steps of this page and the questions."""
    steps = "".join(step_html(page, i) for i in range(len(STEPS.get(page, []))))
    qa = "".join(f'<div class=cs-q>{_e(q)}</div><div class=cs-a>{_e(a)}</div>' for q, a in QA)
    return (CSS + f'<details id=cs-box><summary>● notes</summary>{steps or "<div class=cs-l>Nothing to say here.</div>"}'
            f'<details><summary>Questions</summary>{qa}</details></details>')


def phone():
    body = "".join(f'<div style="color:#999;font-size:12px">{k + 1}. {p}</div>' + step_html(p, i) for k, (p, i) in enumerate(ORDER))
    qa = "".join(f'<div class=cs-q>{_e(q)}</div><div class=cs-a>{_e(a)}</div>' for q, a in QA)
    return CSS + body + '<div class=cs-t style="margin-top:18px">Questions</div>' + qa
