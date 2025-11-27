use rig::message::Message;
use rig::{client::CompletionClient, client::Provider, client::ProviderClient, completion::Prompt};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod custom_agents;
mod custom_tools;
mod hooks;

#[tokio::main]
async fn main() {
    // Build the base provider for agents. This can be different for each agent if desired.
    // We can't .into_agent_builder() here because that isn't clone.
    let agent_base = rig::providers::openai::Client::from_env()
        .completion_model("ibm-granite/granite-4.0-h-small")
        .completions_api();

    // Build our custom agents here
    let aoc_decomposition_agent =
        custom_agents::AocDecompositionAgent::new(agent_base.clone().into_agent_builder(), 5);

    let python_coding_agent =
        custom_agents::PythonCodingAgent::new(agent_base.clone().into_agent_builder(), 0);

    let aoc_critic_agent =
        custom_agents::AocCriticAgent::new(agent_base.clone().into_agent_builder(), 10);

    // Build the main orchestrator agent
    let agent = rig::providers::openai::Client::from_env()
        .completion_model("ibm-granite/granite-4.0-h-small")
        .completions_api()
        .into_agent_builder()
        .preamble(
            r#"You are an expert orchestration assistant that helps users with their Advent of Code challenges.
        You have access to various tools to assist with these challenges.
        Your primary goal is to leverage these tools effectively to help the user solve their problems.

        Do the following in order:
        1. Retrieve the decomposed problem statement for the specified day using the appropriate tool.
        2. Solve each subproblem using the Python Coding Agent.
        3. Critique the proposed solution using the AOC Critic Agent.
        
        Until you get positive feedback from the critic, iterate on the solution using the tools at your disposal.
        "#
        )
        .tool(custom_tools::GetCurrentDate)
        .tool(aoc_decomposition_agent)
        .tool(python_coding_agent)
        .tool(aoc_critic_agent)
        .build();

    let mut history: Vec<Message> = Vec::new();

    let hook = hooks::SessionIdHook {
        session_id: "DEADBEEF",
    };

    let prompt = String::from("Can you solve Advent of Code 2024 Day 22?");

    // Prompt the model and print its response
    let response = agent
        .prompt(&prompt)
        .with_history(&mut history)
        .with_hook(hook)
        .multi_turn(20)
        .await
        .unwrap();

    // println!("\nAgentic Loop Details:");
    // for (i, message) in history.iter().enumerate() {
    //     match message {
    //         Message::User { content } => println!(
    //             "\nUser [{}]: {}",
    //             i,
    //             serde_json::to_string_pretty(content).expect("Failed to serialize user message")
    //         ),
    //         Message::Assistant { content, .. } => println!(
    //             "Assistant [{}]: {}",
    //             i,
    //             serde_json::to_string_pretty(content)
    //                 .expect("Failed to serialize assistant message")
    //         ),
    //     }
    // }

    println!("Original Prompt: {prompt}\n\nFinal Response: {response}");
}
