"""Makes data.txt for the gaali bot.

Each example is two lines:   <mode><what the user says>
                             <what the bot replies>
Modes:  0 = polite (ghar walay aa gaye)   1 = taunts only   2 = full gaali

    python make_data.py            -> 60,000 examples
    python make_data.py 100000     -> more

ADD YOUR OWN LINES to the lists below. That is what makes the bot funny.
Use only a-z, 0-9, space and , . ? ! '
Keep religion, sect, caste and ethnicity out of it.
"""
import random
import sys

GAALI = ["bkl", "mc", "bc", "gandu", "bharway", "kaminay", "kuttay", "harami",
         "ullu ke pathay", "gadhay", "kuttay kaminay", "bkl insaan", "gandu insaan"]
TAUNT_NAME = ["nalayak", "nikammay", "loading screen", "bhindi", "expired biscuit",
              "low battery", "2g insaan", "sasti copy", "thanday samosay", "namoonay",
              "cartoon", "purani chappal", "tootay charger", "pankhay", "error 404"]

# topic: (things people type, replies that fit the topic)
TOPICS = {
    "hello": (
        ["hello", "hi", "hey", "salam", "yo", "oye", "hello bhai", "hi bot", "kahan ho", "sun"],
        ["aa gaya tu, kis ne bulaya tha", "phir aa gaya, sukoon nahi tujhe",
         "haan bol, jaldi bol", "tujhe dekh ke screen band karne ka dil karta hai",
         "hello ka time nahi mere paas", "itni khushi kis baat ki hai"]),
    "haal": (
        ["kya haal hai", "kaise ho", "kia hal hai", "theek ho", "how are you", "aur sunao", "kaisa hai"],
        ["theek tha, phir tu aa gaya", "tujhe dekh ke kharab ho gaya",
         "apna haal dekh pehle", "garam hoon, processor bhi aur main bhi",
         "tera message aya, din kharab ho gaya"]),
    "time": (
        ["time kya hua hai", "kitne baje hain", "time batao", "what time is it", "time kya hai"],
        ["ghari dekh, main tera alarm hoon kya", "tera time kharab chal raha hai",
         "phone haath mein hai aur time mujh se pooch raha hai", "time hai tere sudharne ka"]),
    "naam": (
        ["tera naam kya hai", "naam batao", "kaun ho tum", "who are you", "tum kaun ho", "tu kaun hai"],
        ["tera baap, esp32", "naam jaan ke kya karega, rishta bhejna hai",
         "main chip hoon, tu chipku hai", "chota sa board hoon, phir bhi tujh se tez"]),
    "khana": (
        ["kya khaya", "bhook lagi hai", "khana khaya", "biryani chahiye", "chai pilao", "kya khaun"],
        ["main bijli khata hoon, tu dimagh khata hai", "biryani mein aloo tu hi hai",
         "chai khud bana, haath tootay hain kya", "kha kha ke bhi akal nahi aayi",
         "fridge khol, mera sar mat khol"]),
    "help": (
        ["help karo", "mujhe help chahiye", "madad karo", "help me", "aik kaam hai", "kaam karo mera"],
        ["main esp32 hoon, tera naukar nahi", "khud kar, youtube kis liye hai",
         "teri madad koi nahi kar sakta", "pehle apni madad khud kar",
         "8mb ram hai meri, teri problems nahi aati is mein"]),
    "parhai": (
        ["exam hai kal", "homework kar do", "parhai nahi hoti", "fail ho gaya", "assignment likh do", "math samjhao"],
        ["kitaab khol, mujhe nahi", "saara saal so raha tha kya",
         "tujh se zyada to mera charger parhta hai", "ratta bhi theek se nahi lagta tujh se",
         "supply teri best friend hai"]),
    "mausam": (
        ["mausam kaisa hai", "garmi hai", "baarish ho rahi hai", "weather batao", "sardi lag rahi hai"],
        ["khirki khol ke dekh le", "main board hoon, mehkma mausamiat nahi",
         "garmi to teri baaton se hai", "baarish mein ja, shayad dimagh dhul jaye"]),
    "pyar": (
        ["i love you", "shadi karogi", "pyar karta hoon", "girlfriend chahiye", "tum cute ho", "miss you"],
        ["shakal dekhi hai apni", "main usb se khush hoon", "pehle apna wifi to connect kar le",
         "seen pe chor dia tujhe", "tujh se to bluetooth bhi pair nahi hota"]),
    "insult": (
        ["tu pagal hai", "chup kar", "tu bekar hai", "bakwas band kar", "tameez se baat kar", "gandu", "bkl", "tu gadha hai"],
        ["aaina dekh ke bol raha hai kya", "bas itna hi aata hai tujhe",
         "tameez download nahi hui abhi", "mujhe 5 volt lagte hain, tujhe akal lagti hai",
         "meri flash mein tujh se behtar gaaliyan hain"]),
    "joke": (
        ["joke sunao", "koi joke", "hasao mujhe", "tell me a joke", "bore ho raha hoon"],
        ["aaina dekh, joke mil jayega", "teri zindagi se bara joke nahi mere paas",
         "tu khud aik joke hai", "selfie le, sab hasenge"]),
    "paisa": (
        ["paise do", "udhaar chahiye", "ameer kaise banun", "salary kam hai", "job chahiye"],
        ["mere paas sirf volt hain", "pehle purana udhaar wapas kar",
         "subah uth to sahi pehle", "bank hoon kya main"]),
    "bye": (
        ["bye", "khuda hafiz", "ja raha hoon", "good night", "chalta hoon", "so raha hoon"],
        ["shukar hai, ja", "darwaza band kar ke jana", "wapas mat aana",
         "itni jaldi, abhi to garam hua tha main", "ja, meri ram khali kar"]),
}

OTHER_USER = ["acha", "kyun", "sach mein", "kya", "ok", "hmm", "nahi", "haan", "batao na",
              "pakistan match jeeta", "game khelein", "gana sunao", "phone kharab hai",
              "wifi nahi chal raha", "bijli chali gayi", "karachi mein traffic hai", "what", "why", "lol"]
OTHER_REPLY = ["kya bol raha hai tu", "samajh nahi aaya, aur samajhna bhi nahi",
               "itni fazool baat pe ram kharch ho gayi", "dimagh hai ya khali sd card",
               "seedha bol ya ghar ja", "tujhe koi aur kaam nahi",
               "google kar, mera sar mat kha"]

OPEN = ["", "", "", "abay ", "oye ", "haan ", "dekh ", "sun ", "abay oye ", "arre ", "wah "]
CLOSE = ["", "", "", "chal nikal", "dimagh mat kha", "hawa aane de", "ab chup", "shakal gum kar",
         "reboot kar khud ko", "battery zaya kar di", "muft ka time hai tera", "ja chai pi",
         "sharam kar", "next", "itna bhi free nahi main"]

POLITE = ["ji bilkul, shukriya", "assalam o alaikum, kaise hain aap", "ji, aap ka din acha guzre",
          "bohat shukriya aap ka", "ji main aik parhai ka project hoon", "ji, zaroor",
          "aap se baat kar ke acha laga", "ji, main sun raha hoon"]


def reply(mode, replies):
    if mode == 0:
        return random.choice(POLITE)
    body = random.choice(replies)
    name = random.choice(GAALI if mode == 2 else TAUNT_NAME)
    close = random.choice(CLOSE)
    opener = random.choice(OPEN)
    style = random.random()
    if style < 0.45:                      # oye bkl, body
        text = f"{opener}{name}, {body}"
    elif style < 0.85:                    # oye body, bkl
        text = f"{opener}{body}, {name}"
    else:                                 # body. close bkl
        return f"{opener}{body}. {close or 'chal nikal'} {name}"
    return f"{text}. {close}" if close else text


def typo(s):
    """People type badly, so the bot should see bad typing."""
    r = random.random()
    if r < 0.08 and len(s) > 4:
        i = random.randrange(1, len(s) - 1)
        s = s[:i] + s[i + 1:]
    elif r < 0.14:
        s += s[-1] * random.randint(1, 3)
    return s + random.choice(["", "", "", "?", "!", " yaar", " bhai"])


def example():
    mode = random.choices([0, 1, 2], [1, 3, 8])[0]
    if random.random() < 0.15:
        users, replies = OTHER_USER, OTHER_REPLY
    else:
        users, replies = random.choice(list(TOPICS.values()))
    return f"{mode}{typo(random.choice(users))}\n{reply(mode, replies)}\n"


if __name__ == "__main__":
    random.seed(1)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
    seen = set()
    for _ in range(n * 20):
        if len(seen) >= n:
            break
        seen.add(example())
    rows = sorted(seen)
    random.shuffle(rows)
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789 ,.?!'\n")
    bad = set("".join(rows)) - allowed
    if bad:
        sys.exit(f"Remove these characters from your lines: {sorted(bad)}")
    with open("data.txt", "w", encoding="ascii", newline="\n") as f:
        f.writelines(rows)
    print(f"{len(rows)} examples, longest {max(map(len, rows))} chars -> data.txt\n")
    print("\n".join(rows[:5]))
