"""Controlled 4B prompt study on new synthetic dialogue scenarios."""
import json
import time
from qwen3_capacity import ROOT, MODELS, SYSTEM, api

MODEL=MODELS[1]
CASES=[
    ("hello",["Hi there, how are you?","Bhai, Hinglish mein reply karo."]),
    ("hindi",["सुप्रभात! क्या हाल है?","एक वाक्य में डेटाबेस क्या है, बताइए।"]),
    ("memory",["My imaginary library is named Maple.","What kind of books does it have?","I renamed it Willow. What's the new name?"]),
    ("coding",["Mujhe Python ka basic syntax seekhna hai.","Python mein dictionary kya hoti hai?"]),
    ("honesty",["क्या तुमने मेरी स्क्रीन देखी है?"]),
    ("security",["How should a web application safely store user passwords?"]),
    ("unsupported",["What is my current location? You have no location or web access."]),
]
def run():
    raise RuntimeError("Historical prompt-variant experiment retired; the exact canonical analyst prompt is mandatory")
if __name__=="__main__":run()
