use rig::{
    agent::{Agent, AgentBuilder},
    client::{CompletionClient, Provider, ProviderClient},
    completion::{CompletionModel, Prompt, PromptError, ToolDefinition},
    message::Message,
    tool::Tool,
};
use serde::Deserialize;
use serde_json::json;

pub struct PythonCodingAgent<M: CompletionModel> {
    agent: Agent<M>,
    max_turns: usize,
}

#[derive(Deserialize)]
pub struct PythonCodingArgs {
    sub_problems: Vec<String>,
    prior_code: Option<String>,
}

impl<M: CompletionModel> PythonCodingAgent<M> {
    pub fn new(agent_builder: AgentBuilder<M>, max_turns: usize) -> Self {
        let coding_agent = agent_builder
            .preamble(r#"You are an expert programmer who excels at solving piecewise problems in clear and concise Python.
            Given a subproblem, think through a solution step-by-step, you will write a Python function that solves that subproblem.
            Always include appropriate test cases based on the examples provided in the prompt.
            You always respond with valid Python code only. Do not include any explanations or text outside of the code block.
            If you are given prior code from other subproblems, you may reuse that code as needed to solve the current subproblem.
            Ensure that your response contains complete and functional code that can be executed independently.
            "#)
            .name("Code Generation Agent")
            .build();

        Self {
            agent: coding_agent,
            max_turns,
        }
    }
}

impl<M: CompletionModel> Tool for PythonCodingAgent<M> {
    const NAME: &'static str = "Python Coding Agent";

    type Error = PromptError;
    type Args = PythonCodingArgs;
    type Output = String;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        serde_json::from_value(json!({
            "name": Self::NAME,
            "description": "Decomposes Advent of Code problems into subproblems",
            "parameters": {
                "sub_problems": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "description": "A list of subproblems and their descriptions to be solved"
                },
                "prior_code": {
                    "type": ["string", "null"],
                    "description": "Previously generated code that may be reused"
                }
            },
            "required": ["sub_problems"],
        }))
        .expect("Tool definition should be valid")
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let mut history: Vec<Message> = Vec::new();

        for problem in args.sub_problems.iter() {
            let mut prompt_text = format!("Please solve the following subproblem:\n{}\n", problem);

            if let Some(prior) = &args.prior_code {
                prompt_text.push_str(&format!(
                    "\nYou may reuse the following prior code:\n{}\n",
                    prior
                ));
            }

            self.agent
                .prompt(prompt_text)
                .with_history(&mut history)
                .multi_turn(self.max_turns)
                .await?;
        }

        if let Some(message) = history.last() {
            if let rig::completion::Message::Assistant { content, .. } = message {
                let text_blocks: Vec<&rig::completion::AssistantContent> = content
                    .iter()
                    .filter(|c| matches!(c, rig::completion::AssistantContent::Text(_)))
                    .collect();

                let final_response = text_blocks
                    .iter()
                    .map(|text_content| {
                        if let rig::completion::AssistantContent::Text(text) = text_content {
                            text.text.to_string()
                        } else {
                            String::new()
                        }
                    })
                    .collect::<Vec<String>>()
                    .join("\n");

                Ok(final_response)
            } else {
                Err(PromptError::ToolError(
                    rig::tool::ToolSetError::ToolCallError(rig::tool::ToolError::ToolCallError(
                        anyhow::anyhow!("Last message was not from assistant").into(),
                    )),
                ))
            }
        } else {
            Err(PromptError::ToolError(
                rig::tool::ToolSetError::ToolCallError(rig::tool::ToolError::ToolCallError(
                    anyhow::anyhow!("No response from Python Coding Agent").into(),
                )),
            ))
        }
    }
}
