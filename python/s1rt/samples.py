"""Texts and questions for the checks. Written for this repository."""
TEXTS = [
    "The package arrived two days early and everything was inside.",
    "My order never came and nobody answers the phone.",
    "I asked for no onions. There are onions.",
    "Thanks, the new battery works perfectly!",
    "Is the store open on Sunday?",
    "The app closes every time I open my profile.",
    "Great, another update that breaks the search.",
    "Please change my delivery address to the office.",
    "The soup was cold and the bread was hard.",
    "We had a lovely evening, the staff were so kind.",
    "You charged me twice for one ticket.",
    "The jacket is fine but the colour is different from the photo.",
    "ok",
    "WHERE IS MY REFUND???",
    "I do not hate it, but I would not buy it again.",
    "bhai khana thanda tha, refund chahiye",
    "Le café était parfait, merci beaucoup.",
    "खाना बहुत अच्छा था",
    "The meeting moved to 3:30 pm, room 12.",
    "I waited 45 minutes, then the driver cancelled 😡",
    "The manual has 3 mistakes on page 7: see the wiring picture, the voltage, and the part number.",
    "Line one.\nLine two.\n\nLine four, after an empty line.",
    "The first week was good, the second week was slower, and after a month the fan became so loud that I "
    "put the machine in another room. The seller replied quickly but asked me to pay for the return.",
    "Could someone explain how to export my data before I close the account?",
]
QUESTIONS = [
    ("What is the sentiment of this text?", ["negative", "neutral", "positive"], "choice"),
    ("Is the writer angry?", ["yes", "no"], "boolean"),
    ("Is this a complaint?", ["yes", "no"], "boolean"),
    ("Rate the sentiment from 1 (very negative) to 5 (very positive).", ["1", "2", "3", "4", "5"], "score"),
    ("What is this text about?", ["food", "delivery", "price", "staff", "app"], "choice"),
]
# Hard cases for the tokenizer: the C++ engine must give the same ids as Python.
TOKENIZER_TEXTS = [
    "The delivery was late again and the food was cold", "😡😡 worst service ever!!!", "खाना बहुत ठंडा था",
    "café crème brûlée était parfait", "a | b [TEXT] [QUESTION] [OPTIONS] tricky", "word " * 500, "",
    "   leading and trailing spaces   ", "line one\nline two\n\nline four", "tabs\tand\tsymbols #@$%^&*()",
    "URL https://example.com/a?b=c and email a@b.co", "Numbers 3.14, 1,000,000 and 42%", "日本語のテキストです",
    "Mixed: thanks a lot 🙏 बहुत अच्छा", "ALL CAPS ANGRY TEXT", "can't won't don't it's", "<|endoftext|> is plain text here",
]
