import pytest  # We'll install this free tester (simple commands below)
from test_langgraph import research_node, llm_node, critic_node, boss_node, graph, AgentState  # Import your nodes/state/graph
from researcher import auto_research  # Your scraper tool

# Test research: Should fetch non-empty data (like checking your scout brings something back)
def test_research_node():
    state = {"query": "test query"}  # Fake input
    result = research_node(state)
    assert 'research_data' in result, "No research data returned!"
    assert len(result['research_data']) > 0, "Research data is empty!"
    assert not result['research_data'].startswith("Error:"), "Research failed unexpectedly!"
    print("Research test passed—good fetch!")

# Test LLM: Should output a clean list (like ensuring summarizer sticks to notes)
def test_llm_node():
    state = {
        "query": "test query",
        "research_data": "Test data: Hierarchical, Decentralized, Hybrid.",  # Fake good data
        "loop_count": 0
    }
    result = llm_node(state)
    summary = result['summary']
    assert summary.startswith("1."), "Summary doesn't start with a list!"
    assert "\n2." in summary and "\n3." in summary, "Missing full top 3 list!"
    assert "NOTHING ELSE" not in summary, "Extras snuck in—should be pure list!"
    print("LLM test passed—clean summary!")

# Test critic: Should approve good summaries or suggest bullets (like reviewer giving thumbs up or fixes)
def test_critic_node():
    good_state = {"summary": "1. Test\n2. Test\n3. Test"}  # Fake clean
    good_result = critic_node(good_state)
    assert "Approved" in good_result['feedback'], "Didn't approve good summary!"
    
    bad_state = {"summary": "Blah blah 1. Test"}  # Fake with extras
    bad_result = critic_node(bad_state)
    assert "-" in bad_result['feedback'], "Didn't suggest refinements for bad summary!"
    assert "Approved" not in bad_result['feedback'], "Approved a bad one by mistake!"
    print("Critic test passed—smart reviews!")

# New: Test full graph (integration—runs whole swarm with mocks, checks end-to-end)
def test_full_graph():
    # Mock research (fake data to skip web, avoid loops)
    fake_state = {
        "query": "test query",
        "research_data": "Test data: Hierarchical, Decentralized, Hybrid.",  # Good input for clean path
        "loop_count": 0
    }
    # Run graph (starts from llm since research mocked)
    final_state = graph.invoke(fake_state)
    assert 'final_summary' in final_state, "No final summary generated!"
    summary = final_state['final_summary']
    lines = summary.strip().split("\n")
    assert len(lines) == 3, f"Summary not exactly 3 items: {len(lines)} found!"
    assert lines[0].startswith("1."), "Doesn't start with 1."
    assert lines[1].startswith("2."), "Missing 2."
    assert lines[2].startswith("3."), "Missing 3."
    assert final_state.get('loop_count', 0) < 4, "Too many loops—inefficient!"
    # Optional: Check no boss if critic approved (usage=0 if no xAI)
    assert 'boss' not in str(final_state), "Boss triggered unnecessarily—critic should approve good ones!"
    print("Full graph test passed—smooth end-to-end!")

# Run all tests (pytest will auto-find them)
if __name__ == "__main__":
    pytest.main([__file__, "-v"])  # -v for detailed output