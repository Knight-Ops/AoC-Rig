use rig::{
    agent::{Agent, AgentBuilder},
    completion::{CompletionModel, Prompt, PromptError, ToolDefinition},
    tool::Tool,
};
use serde::Deserialize;
use serde_json::json;

use crate::custom_tools;

pub struct AocCriticAgent<M: CompletionModel> {
    agent: Agent<M>,
    max_turns: usize,
}

#[derive(Deserialize)]
pub struct AocCriticArgs {
    year: u32,
    day: u32,
    solution: String,
}

impl<M: CompletionModel> AocCriticAgent<M> {
    pub fn new(agent_builder: AgentBuilder<M>, max_turns: usize) -> Self {
        let decomposition_agent = agent_builder
            .preamble(r#"You are an expert analyst for word problems and code associated with them. 
            Always start by retrieving the full Advent of Code puzzle for the specified day using the appropriate tool.

            Given a solution implemention, your job is to think through the puzzle step by step and identify if there are any flaws or edge cases that have not been handled correctly.
            If you identify any issues, provide clear and concise feedback on what needs to be improved or fixed in the implementation.
            If the implementation is correct and handles all edge cases, provide positive feedback confirming its correctness."#)
            .tool(custom_tools::GetAocPrompt)
            .build();

        Self {
            agent: decomposition_agent,
            max_turns,
        }
    }
}

impl<M: CompletionModel> Tool for AocCriticAgent<M> {
    const NAME: &'static str = "Advent of Code Critic Agent";

    type Error = PromptError;
    type Args = AocCriticArgs;
    type Output = String;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        serde_json::from_value(json!({
            "name": Self::NAME,
            "description": "Critiques Advent of Code solutions for flaws and edge cases",
            "parameters": {
                "year": {
                    "type": "integer",
                    "description": "The year of the Advent of Code problem"
                },
                "day": {
                    "type": "integer",
                    "description": "The day of the Advent of Code problem"
                },
                "solution": {
                    "type": "string",
                    "description": "The proposed solution to the Advent of Code problem"
                }

            },
            "required": ["year", "day", "solution"],
        }))
        .expect("Tool definition should be valid")
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let prompt = format!(
            "Please analyze the Advent of Code problem for {} day {}\nHere is the proposed solution:\n{}",
            args.year, args.day, args.solution
        );

        self.agent.prompt(prompt).multi_turn(self.max_turns).await
    }
}
