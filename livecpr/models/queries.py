"""The two questions a multimodal model is asked at every decision step.

The *correction query* asks which correction an instructor should give now, with the twenty
corrective actions of the benchmark and "nothing is wrong" as options. The *predicate query* asks
which step of the procedure is being performed. Both are multiple-choice questions answered with
one letter, so one forward pass yields a score for every option and nothing has to be generated.
"""

from __future__ import annotations

from dataclasses import dataclass

SETTING = ("Adult CPR, on a manikin or a person. One or several people may be present; the rescuer performs the CPR. "
           "The clip is the last 4 seconds.")
"""System prompt of both queries."""

CORRECTIONS = {
    "scene": "did not check that the scene is safe",
    "response": "did not check responsiveness properly",
    "call_help": "did not call for help or get a defibrillator",
    "assess_breathing_pulse": "did not check breathing or pulse properly",
    "prepare_patient": "did not position the patient or expose the chest",
    "hand_placement": "hands are in the wrong place or wrong hand position",
    "posture_arms": "arms are bent or the body is not above the hands",
    "rate": "compressions are too fast or too slow",
    "depth": "compressions are too shallow or too deep",
    "recoil": "the chest does not fully recoil",
    "observe_patient": "not watching the patient during compressions",
    "interruption": "compressions are interrupted too long",
    "airway": "did not clear the mouth or open the airway",
    "ventilation": "wrong breaths or wrong compression to breath ratio",
    "defib_prepare": "defibrillator or pads are not prepared correctly",
    "defib_safety": "did not confirm the rhythm or clear people before the shock",
    "shock_resume": "did not shock or did not resume compressions at once",
    "reassess": "did not reassess the patient",
    "post_care": "post-resuscitation care is missing",
    "sequence": "the steps are in the wrong order or too slow",
}
"""Corrective actions of the benchmark, as they are named to the model."""

PREDICATES = {
    "arms_straight": "compressing with straight arms and the shoulders directly above the hands",
    "call_help": "calling for help, asking someone to call the emergency number or to bring a defibrillator (by voice or gesture)",
    "check_breathing": "checking breathing: looking at the chest, or ear close to the patient's mouth and nose",
    "check_cspine": "running the hands along the patient's neck to check the cervical spine",
    "clear_mouth": "putting fingers into the patient's mouth or removing dentures",
    "clear_people": "telling or gesturing others to stand clear before a shock",
    "compressions": "performing chest compressions",
    "counting_aloud": "the rescuer counting compressions aloud",
    "defib_handle": "handling a defibrillator or AED: switching it on, selecting energy or charging",
    "expose_chest": "opening or removing the patient's clothing to expose the chest",
    "hands_on_chest": "placing the heel of the hand on the center of the patient's chest, other hand on top, fingers interlocked",
    "head_tilt": "tilting the patient's head back and lifting the chin",
    "instructor_present": "a second person (instructor or examiner) speaking to or correcting the rescuer",
    "pads_on_chest": "placing defibrillator pads or paddles on the patient's chest",
    "position_patient": "moving the patient, removing a pillow or placing a board under the back",
    "post_care": "turning the patient onto the side, tidying equipment, washing hands or writing a record",
    "pulse_neck": "pressing two fingers on the side of the patient's neck to feel the pulse",
    "reassess": "stopping to check the patient again: breathing, pulse, pupils or the monitor",
    "rescue_breath": "sealing the mouth or a mask on the patient's mouth and blowing",
    "rescuer_speaks": "the rescuer saying anything aloud",
    "scene_check": "looking around the room or saying aloud that the scene is safe",
    "shock": "delivering a shock by pressing the shock button or paddle buttons",
    "shout_patient": "shouting at or speaking to the patient to check for a response",
    "tap_shoulders": "tapping or shaking the patient's shoulders",
    "two_rescuers": "two people working on the patient at the same time",
}
"""Step predicates, in the order in which they are listed to the model."""

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"
NONE_LETTER = "Z"


@dataclass(frozen=True)
class Query:
    """A multiple-choice question.

    Attributes:
        names: Names of the options, in the order of their letters.
        text: The question with its lettered options; the last option, ``Z``, is "none".
    """

    names: tuple
    text: str

    @property
    def letters(self) -> str:
        """Letters of the options, followed by the letter of "none"."""
        return LETTERS[: len(self.names)] + NONE_LETTER


def _query(question: str, options: dict, none: str) -> Query:
    lines = [f"{letter}. {text}" for letter, text in zip(LETTERS, options.values())]
    return Query(tuple(options), "\n".join([question, *lines, f"{NONE_LETTER}. {none}", "Answer with one letter."]))


CORRECTION_QUERY = _query("You are a CPR instructor watching live. Which correction should be given to the rescuer right now?",
                          CORRECTIONS, "Nothing is wrong right now.")
PREDICATE_QUERY = _query("Which of these is happening in this clip?", PREDICATES, "None of these.")


def user_prompt(query: Query, speech: str) -> str:
    """Text of the user turn: what the rescuer said in the last 12 seconds, then the question."""
    return f"Rescuer speech in the last 12 seconds: {speech}\n{query.text}"
