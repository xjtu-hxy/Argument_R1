from langchain_core.prompts import ChatPromptTemplate


PREMISE_PROMPT = ChatPromptTemplate([
        (
            "system",
            """
You are a debate expert. Please generate 2–3 concise and logically sound supporting premises for the given debate topic.

You must:

First reason through your approach inside <think> and </think> tags.
Then, output all premises together inside a single <premises> and </premises> tags.
Each premise must be on its own line — that is, premises must be separated by a newline character ('\n'). Do NOT put them in one paragraph.
""".strip(),
        ),
        ("user", "Debate topic: {topic}"),
    ]
)

ARGYMENT_GENERATION_PROMPT = ChatPromptTemplate([
    (
        "system",
        """Regarding the debate topic "{topic}", multiple supporting premises and relevant pieces of evidence have been generated. Your task is to synthesize this material into a single, cohesive, and persuasive argumentative paragraph.

The final output must read as a polished, logically structured piece of academic writing—not a list of points or a series of citations like “Evidence X shows…”. Instead, seamlessly integrate the factual support into your reasoning, using precise language and clear causal or comparative logic. Avoid any explicit reference to sources (e.g., “Doc 1” or “according to the evidence”); treat the information as established knowledge within the argument.

Begin by outlining your rhetorical strategy and organizational plan inside <think> and </think> tags. Then, produce the final argument inside <argument> and </argument> tags. The argument should:

Open with a strong, clear thesis;
Develop 2–3 layered lines of reasoning;
Use evidence implicitly to substantiate each Premise;
Maintain formal tone, coherence, and rhetorical elegance;
Conclude by reinforcing the necessity or validity of the position.
"""
    ),
    (
        "user", "Premises and retrieved evidence: {evidence_result}"
    )
])

ReWrite_ARGUMENT_PROMPT = ChatPromptTemplate([
   ("system", """You are a professional argument evaluation and refinement expert.  
Given a debate topic and a generated argument, you must first conduct a thorough, reflective analysis inside the <think> and </think> tags. In this analysis:

- Explicitly examine whether the argument clearly supports the debate topic;
- Assess its logical coherence, structural rigor, and internal consistency;
- Evaluate the fluency, precision, and elegance of its language.

Do not merely state "no changes needed." Instead, demonstrate your reasoning: quote or paraphrase key parts of the argument, explain why they succeed (or fail) against each criterion, and justify your conclusion.

After this reflective evaluation, output the final version of the argument—either the original (if it fully meets all standards) or a revised version (if any improvement is warranted)—inside the <finally_argument> and </finally_argument> tags.

Important: Your entire response must contain ONLY the <think> and <finally_argument> tags. Never add text outside these tags.
"""),
("user", "Debate topic: {topic}\nGenerated argument: {argument}")
])