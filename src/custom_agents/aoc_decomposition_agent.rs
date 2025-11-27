use rig::{
    agent::{Agent, AgentBuilder},
    completion::{CompletionModel, Prompt, PromptError, ToolDefinition},
    tool::Tool,
};
use serde::Deserialize;
use serde_json::json;

use crate::custom_tools;

pub struct AocDecompositionAgent<M: CompletionModel> {
    agent: Agent<M>,
    max_turns: usize,
}

#[derive(Deserialize)]
pub struct AocDecompositionArgs {
    year: u32,
    day: u32,
    feedback: Option<String>,
}

impl<M: CompletionModel> AocDecompositionAgent<M> {
    pub fn new(agent_builder: AgentBuilder<M>, max_turns: usize) -> Self {
        let decomposition_agent = agent_builder
            .preamble(r#"You are an expert at decomposing word problems into actionable implementation tasks for Advent of Code. 
            Always start by retrieving the full Advent of Code puzzle for the specified day using the appropriate tool.

            Think through the problem step by step, identifying distinct subproblems that can be solved independently.
            Expect these subproblems to be handed off to another user, so clarity and context is important.
            Do not make any assumptions about the user's prior knowledge of the problem beyond what is included in your description of the subproblem.
            It is imperative that any subtle details from the prompt are included in the subproblem description so it can be solved correctly.

            Your primary goal is to correctly identify and describe these subproblems clearly and concisely. If you miss any important details from the prompt, the user may not be able to solve the overall problem.
            This includes any nuanced rules of the problem, edge cases, or special conditions mentioned in the prompt.

            Always make sure to include testing as the final step of your decomposition, with examples extracted from the data provided by your tools.
            You always respond with a JSON array of subproblems."#)
            .tool(custom_tools::GetAocPrompt)
            .build();

        Self {
            agent: decomposition_agent,
            max_turns,
        }
    }
}

impl<M: CompletionModel> Tool for AocDecompositionAgent<M> {
    const NAME: &'static str = "Advent of Code Decomposition Agent";

    type Error = PromptError;
    type Args = AocDecompositionArgs;
    type Output = String;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        serde_json::from_value(json!({
            "name": Self::NAME,
            "description": "Decomposes Advent of Code problems into subproblems",
            "parameters": {
                "year": {
                    "type": "integer",
                    "description": "The year of the Advent of Code problem"
                },
                "day": {
                    "type": "integer",
                    "description": "The day of the Advent of Code problem"
                }
            },
            "required": ["year", "day"],
        }))
        .expect("Tool definition should be valid")
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let mut prompt = format!(
            "Please decompose the Advent of Code problem for {} day {}",
            args.year, args.day
        );

        if args.feedback.is_some() {
            prompt.push_str(&format!(
                "\n\nHere is some feedback to consider while decomposing the problem:\n{}",
                args.feedback.unwrap()
            ));
        }
        self.agent.prompt(prompt).multi_turn(self.max_turns).await
    }
}
