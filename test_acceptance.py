"""
Acceptance Test Suite for RAG Agent
Tests all 5 required acceptance criteria
"""

import os
from main import RAGAgent
from dotenv import load_dotenv
import time
load_dotenv()


def test_rag_agent(pdf_path: str):
    """Run all acceptance tests"""
    
    # Initialize agent
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set")
        return
    
    agent = RAGAgent(api_key)
    
    # Ingest PDF
    print("Ingesting PDF...")
    agent.ingest_pdf(pdf_path)
    print("\nStarting acceptance tests...\n")
    
    # Test cases
    tests = [
        {
            "name": "Test 1: Grounded fact question",
            "question": "What are the major business segments discussed in the document?",
            "expect_answer": True,
            "expect_citations": True
        },
        {
            "name": "Test 2: Numeric question",
            "question": "What is the consolidated total income in H1-26?",
            "expect_answer": True,
            "expect_citations": True
        },
        {
            "name": "Test 3: Cross-section question",
            "question": "What drivers are mentioned for EBITDA changes in H1-26?",
            "expect_answer": True,
            "expect_citations": True
        },
        {
            "name": "Test 4: Negative control",
            "question": "What is the CEO's email address?",
            "expect_answer": False,
            "expect_citations": False
        }
    ]
    
    results = []
    
    # Run tests 1-4
    for test in tests:
        print("="*80)
        print(f"{test['name']}")
        print("="*80)
        print(f"Question: {test['question']}\n")
        
        result = agent.ask(test['question'], show_retrieval=True)
        
        print(f"\nAnswer: {result['answer']}")
        print(f"Citations: {result['citations']}")
        print(f"Is Grounded: {result['is_grounded']}")
        print(f"Not Found: {result['not_found']}")
        
        # Evaluate
        passed = True
        if test['expect_answer'] and result['not_found']:
            passed = False
            print("❌ FAILED: Expected answer but got 'not found'")
        elif not test['expect_answer'] and not result['not_found']:
            passed = False
            print("❌ FAILED: Expected 'not found' but got answer")
        elif test['expect_citations'] and not result['citations']:
            passed = False
            print("❌ FAILED: Expected citations but none found")
        else:
            print("✅ PASSED")
        
        results.append({
            "test": test['name'],
            "passed": passed,
            "result": result
        })
        
        print("\n")
    
    # Test 5: Conversational follow-up
    print("="*80)
    print("Test 5: Conversational follow-up")
    print("="*80)
    
    agent.reset_conversation()
    
    q1 = "Summarize airport performance in H1-26."
    print(f"Q1: {q1}\n")
    r1 = agent.ask(q1, show_retrieval=True)
    print(f"\nA1: {r1['answer']}")
    print(f"Citations: {r1['citations']}\n")
    
    print("⏳ Waiting 5 seconds before follow-up question...")
    time.sleep(5)
    
    q2 = "Break that down into passenger and cargo changes."
    print(f"Q2: {q2}\n")
    r2 = agent.ask(q2, show_retrieval=True)
    print(f"\nA2: {r2['answer']}")
    print(f"Citations: {r2['citations']}\n")
    
    passed = r2['is_grounded'] and len(r2['citations']) > 0
    if passed:
        print("✅ PASSED: Follow-up answered with citations")
    else:
        print("❌ FAILED: Follow-up not properly grounded")
    
    results.append({
        "test": "Test 5: Conversational follow-up",
        "passed": passed,
        "result": r2
    })
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed_count = sum(1 for r in results if r['passed'])
    total_count = len(results)
    
    for r in results:
        status = "✅ PASS" if r['passed'] else "❌ FAIL"
        print(f"{status}: {r['test']}")
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    print("="*80)


if __name__ == "__main__":
    pdf_path = input("Enter PDF path (default: './AEL_Earnings_Presentation_Q2-FY26.pdf'): ").strip()
    if not pdf_path:
        pdf_path = "./AEL_Earnings_Presentation_Q2-FY26.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF not found at {pdf_path}")
    else:
        test_rag_agent(pdf_path)