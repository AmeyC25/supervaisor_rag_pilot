from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from enhanced_knowledge_base import ProductDoc, create_comprehensive_knowledge_base

from .cache import SemanticCache
from .config import (
    MODEL_EMBED,
    MODEL_MAIN,
    MODEL_SMALL,
    RAW_TURNS_KEPT,
    SUMMARIZE_THRESHOLD_TOKENS,
    TOPK_PASSAGES,
    TOPK_RETRIEVE,
    PIPELINE_LOG_LEVEL,
    model_config,
)
from .index import Doc, EnhancedVectorIndex
from .knowledge import load_product_docs_from_json
from .llm import llm_generate, llm_generate_with_tools, summarize_text
from .local_embeddings import embed_text
from .memory import CachedToolContext, Memory
from .performance import performance_profiler
from .prompts import build_professional_answer_prompt, get_professional_system_prompt
from .providers import openai_client
from .semantic import classify_category_nlp, classify_intent
from .tools import tool_executor, tool_registry
from .utils import token_count
from .recommendation_system import ProductRecommendationSystem
from .canvas_agent import generate_canvas_spec


CONTEXT_REUSE_SIM_THRESHOLD = 0.78
CONTEXT_REUSE_RECENCY_SECONDS = 15 * 60
CLARIFICATION_CONFIDENCE_THRESHOLD = 0.55  # Threshold below which to ask clarifying questions

NO_KB_ANSWER = (
    "I checked our product knowledge base but couldn't find anything on that yet. "
    "Feel free to ask about another item or provide more details."
)
PRODUCTS_FILE = "product.json"
rec_system = ProductRecommendationSystem(
    "not-set",  # Won't error if not set
    PRODUCTS_FILE
)
tool_registry.add_tool_dependencies({"rec_system": rec_system, "TOPK_RETRIEVE": TOPK_RETRIEVE})


logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | pipeline | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
logger.setLevel(PIPELINE_LOG_LEVEL)


class EnhancedPipeline:
    """End-to-end retrieval augmented generation pipeline with clarification support."""

    def __init__(self, index: EnhancedVectorIndex, cache: SemanticCache, memory: Memory):
        self.index = index
        self.cache = cache
        self.memory = memory
        # Load store_json once
        try:
            with open(os.path.join(os.path.dirname(__file__), "..", "product.json"), "r", encoding="utf-8") as f:
                self.store_json = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.store_json = {}

    def _should_clarify(
        self, 
        category: Optional[str], 
        confidence: float, 
        user_q: str, 
        metrics: Dict[str, Any],
        clarification_context: Optional[Dict[str, Any]]
    ) -> bool:
        """Determine if clarification is needed based on confidence and query characteristics."""
        
        # Never clarify if we're in the middle of a clarification process
        if clarification_context is not None:
            return False
        
        # Don't clarify for follow-up queries (they inherit context)
        continuation_score = metrics.get("continuation_score", 0.0)
        if continuation_score > 0.20:
            logger.debug("clarification: skipping (continuation_score=%.2f)", continuation_score)
            return False
        
        # Don't clarify if context was inherited from recent interaction
        if metrics.get("context_inherited", False):
            logger.debug("clarification: skipping (context_inherited=True)")
            return False
        
        # Check if query is too vague (very short)
        query_words = user_q.strip().split()
        if len(query_words) <= 2:
            logger.debug("clarification: needed (query_too_short=%d words)", len(query_words))
            return True
        
        # Check confidence threshold
        if category is None or confidence < CLARIFICATION_CONFIDENCE_THRESHOLD:
            logger.debug("clarification: needed (confidence=%.2f, threshold=%.2f)", 
                        confidence, CLARIFICATION_CONFIDENCE_THRESHOLD)
            return True
        
        # Check for very generic queries
        generic_terms = ['something', 'anything', 'product', 'item', 'thing', 'stuff']
        query_lower = user_q.lower()
        if any(term in query_lower for term in generic_terms) and len(query_words) <= 5:
            logger.debug("clarification: needed (generic_query)")
            return True
        
        logger.debug("clarification: not needed (confidence=%.2f, category=%s)", confidence, category)
        return False

    def _generate_clarifying_questions(
        self, 
        user_q: str, 
        category: Optional[str], 
        confidence: float, 
        metrics: Dict[str, Any],
        previous_responses: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """Generate 3-4 adaptive clarifying questions to narrow down product search."""
        
        questions = []
        query_lower = user_q.lower()
        answered_topics = {resp.get('topic') for resp in previous_responses if resp.get('topic')}
        
        # Question 1: Product category (if very uncertain)
        if 'category' not in answered_topics and (not category or confidence < 0.3):
            questions.append({
                'question': 'What type of product are you looking for? For example, skincare, makeup, fragrance, or haircare?',
                'topic': 'category',
                'priority': 1
            })
        
        # Question 2: Specific concern or need
        concern_keywords = ['dry', 'oily', 'sensitive', 'acne', 'aging', 'wrinkle', 
                           'dark spot', 'dull', 'hydrat', 'brighten', 'firm']
        has_concern = any(keyword in query_lower for keyword in concern_keywords)
        
        if 'concern' not in answered_topics and not has_concern:
            # Adapt based on identified category
            if category in ['skincare', None]:
                questions.append({
                    'question': 'What is your main skin concern? For example, dryness, oiliness, acne, aging, or brightening?',
                    'topic': 'concern',
                    'priority': 2
                })
            elif category == 'haircare':
                questions.append({
                    'question': 'What is your main hair concern? For example, dryness, damage, frizz, or hair fall?',
                    'topic': 'concern',
                    'priority': 2
                })
            elif category == 'makeup':
                questions.append({
                    'question': 'What type of makeup are you interested in? For example, foundation, lipstick, eyeshadow, or mascara?',
                    'topic': 'concern',
                    'priority': 2
                })
        
        # Question 3: Budget or brand preference
        if 'budget' not in answered_topics:
            brand_keywords = ['brand', 'expensive', 'cheap', 'affordable', 'luxury', 'budget']
            has_budget_info = any(keyword in query_lower for keyword in brand_keywords)
            
            if not has_budget_info and len(questions) < 3:
                questions.append({
                    'question': 'Do you have a preferred brand or budget range? For example, affordable, mid-range, or luxury?',
                    'topic': 'budget',
                    'priority': 3
                })
        
        # Question 4: Usage context or additional preferences
        if 'usage' not in answered_topics and len(questions) < 4:
            usage_keywords = ['daily', 'night', 'morning', 'occasion', 'work', 'party']
            has_usage_info = any(keyword in query_lower for keyword in usage_keywords)
            
            if not has_usage_info:
                questions.append({
                    'question': 'When or how do you plan to use this? For example, daily routine, special occasions, or specific times?',
                    'topic': 'usage',
                    'priority': 4
                })
        
        # Sort by priority and limit to 4 questions
        questions.sort(key=lambda x: x['priority'])
        return questions[:4]

    def _enrich_query_with_clarifications(
        self, 
        original_query: str, 
        clarifications: List[Dict[str, str]]
    ) -> str:
        """Enrich the original query with clarification responses."""
        
        if not clarifications:
            return original_query
        
        # Build enriched query
        enriched_parts = [original_query]
        
        for clarification in clarifications:
            answer = clarification.get('answer', '').strip()
            if answer:
                # Clean up the answer
                answer = answer.rstrip('.,;')
                enriched_parts.append(answer)
        
        enriched_query = '. '.join(enriched_parts)
        logger.debug("clarification: enriched query from %d chars to %d chars", 
                    len(original_query), len(enriched_query))
        
        return enriched_query

    def _select_reusable_context(
        self, query_emb: np.ndarray, query_text: str, recent_category: Optional[str] = None,
        continuation_score: float = 0.0, classified_category: Optional[str] = None
    ) -> Optional[Tuple[str, Any, float, float]]:
        """
        Check if any cached tool context is reusable based on similarity.
        Uses adaptive threshold based on query length and continuation signals.
        Returns: (category, cached_context, similarity, age_seconds) or None
        """
        from .utils import cosine

        all_contexts = self.memory.get_all_recent_tool_contexts()
        if not all_contexts:
            logger.debug("context_reuse: none available")
            return None

        logger.debug("context_reuse: inspecting %d cached contexts", len(all_contexts))
        current_time = time.time()
        best_match = None
        best_similarity = 0.0

        # Adaptive threshold based on query characteristics
        query_words = query_text.lower().split()
        query_lower = query_text.lower()
        is_short_query = len(query_words) <= 8

        new_product_signals = ['looking for', 'want', 'need', 'suggest', 'recommend',
                               'show me', 'find', 'get me', 'give me', 'i am looking']
        is_new_request = any(signal in query_lower for signal in new_product_signals)

        adaptive_threshold = CONTEXT_REUSE_SIM_THRESHOLD
        if is_new_request:
            adaptive_threshold = CONTEXT_REUSE_SIM_THRESHOLD
            logger.debug("context_reuse: new request -> threshold %.2f", adaptive_threshold)
        elif is_short_query and continuation_score > 0.10:
            adaptive_threshold = 0.10
            logger.debug("context_reuse: short follow-up -> threshold %.2f", adaptive_threshold)
        elif continuation_score > 0.25:
            adaptive_threshold = 0.40
            logger.debug("context_reuse: continuation -> threshold %.2f", adaptive_threshold)

        for ctx in all_contexts:
            age = current_time - ctx.timestamp
            if age > CONTEXT_REUSE_RECENCY_SECONDS:
                logger.debug("context_reuse: skipping category=%s age=%.1fs", ctx.category, age)
                continue

            cached_query_emb = np.array(ctx.query_embedding, dtype=np.float32)
            similarity = cosine(query_emb, cached_query_emb)

            query_lower = query_text.lower()
            ctx_category_lower = ctx.category.lower()
            ctx_query_lower = ctx.query.lower()

            product_keywords = ['shampoo', 'serum', 'fragrance', 'perfume', 'lipstick', 'blush',
                              'cream', 'lotion', 'oil', 'shoe', 'mascara', 'foundation']

            keyword_matched = False
            for keyword in product_keywords:
                if keyword in query_lower and keyword in ctx_query_lower:
                    keyword_boost = 0.30
                    original_sim = similarity
                    similarity = min(1.0, similarity + keyword_boost)
                    logger.debug(
                        "context_reuse: keyword boost '%s' %.3f -> %.3f",
                        keyword,
                        original_sim,
                        similarity,
                    )
                    keyword_matched = True
                    break

            if classified_category and ctx.category != classified_category and not keyword_matched:
                similarity *= 0.3
                logger.debug(
                    "context_reuse: cross-category penalty cached=%s classified=%s sim=%.3f",
                    ctx.category,
                    classified_category,
                    similarity,
                )

            if recent_category and ctx.category == recent_category and is_short_query:
                similarity_boost = 0.15
                original_sim = similarity
                similarity = min(1.0, similarity + similarity_boost)
                logger.debug(
                    "context_reuse: recent category boost %.3f -> %.3f",
                    original_sim,
                    similarity,
                )

            logger.debug(
                "context_reuse: similarity %.3f threshold %.3f query='%s'",
                similarity,
                adaptive_threshold,
                ctx.query[:50],
            )

            if similarity > best_similarity and similarity >= adaptive_threshold:
                best_similarity = similarity
                best_match = (ctx.category, ctx, similarity, age)

        if best_match:
            logger.debug("context_reuse: match sim=%.3f", best_similarity)
        else:
            logger.debug("context_reuse: no match >= %.3f", adaptive_threshold)

        return best_match

    def _prefetch_primary_tool(self, category: Optional[str], user_query: str) -> Optional[Dict[str, Any]]:
        """Execute the primary recommendation tool ahead of the main LLM call.

        Returns the tool result dict if successful, otherwise None.
        """

        tool = tool_registry.get_tool("product_knowledge_base_retriever")
        if not tool:
            return None

        params: Dict[str, Any] = {"query": user_query}
        if category:
            params["category_hint"] = category

        exec_result = tool_executor.execute_tool(tool, params)
        result_payload = exec_result.get("result")
        if not exec_result.get("success") or not isinstance(result_payload, dict):
            return None

        result_payload.setdefault("cached", exec_result.get("cached", False))
        result_payload.setdefault("from_cache", False)

        return {
            "tool_name": tool.name,
            "result": result_payload,
            "success": result_payload.get("success", True),
        }

    @staticmethod
    def _is_followup_query(user_q: str, continuation_score: float) -> bool:
        lowered = user_q.strip().lower()
        if not lowered:
            return False
        phrases = (
            "yes",
            "yeah",
            "yup",
            "sure",
            "please",
            "tell me more",
            "more about",
            "more details",
            "details",
            "about it",
            "about that",
            "same one",
            "the one",
            "remind",
            "which serum",
            "what about it",
        )
        if any(phrase in lowered for phrase in phrases):
            return True
        return continuation_score >= 0.15

    def _get_followup_context(self, categories: List[Optional[str]]) -> Optional[CachedToolContext]:
        for cat in [c for c in categories if c]:
            ctx = self.memory.get_latest_tool_context(cat)
            if ctx:
                return ctx
        return None

    def handle(
        self, 
        user_q: str, 
        stream_callback: Optional[Callable[[str], None]] = None,
        clarification_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Main pipeline handler with clarification support.
        
        Args:
            user_q: User query text
            stream_callback: Optional callback for streaming responses
            clarification_context: Context from previous clarification round
                
        Returns:
            Dict with spoken_response containing either clarifying question or answer
        """
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()
        answer_tokens: List[str] = []
        request_id = f"req-{int(t_start * 1000)}"

        def log_stage(stage: str, start_time: float, **extra: Any) -> float:
            duration_ms = (time.perf_counter() - start_time) * 1000
            meta = " ".join(f"{k}={v}" for k, v in extra.items() if v is not None)
            logger.info(
                "req_id=%s stage=%s duration_ms=%.2f%s",
                request_id,
                stage,
                duration_ms,
                f" {meta}" if meta else "",
            )
            return duration_ms

        logger.info("req_id=%s event=request_start query=%r clarification=%s", 
                   request_id, user_q, bool(clarification_context))

        def emit(token: str) -> None:
            if not token:
                return
            answer_tokens.append(token)
            if stream_callback:
                stream_callback(token)

        # Handle ongoing clarification flow
        is_clarifying = False
        original_query = user_q
        
        if clarification_context is not None:
            try:
                original_query = clarification_context.get('original_query', user_q)
                gathered_responses = clarification_context.get('gathered_responses', [])
                questions = clarification_context.get('questions', [])
                current_index = clarification_context.get('current_question_index', 0)
                
                # Add current response to gathered responses
                if current_index > 0 and current_index <= len(questions):
                    prev_question = questions[current_index - 1]
                    gathered_responses.append({
                        'question': prev_question.get('question', ''),
                        'answer': user_q,
                        'topic': prev_question.get('topic', 'general')
                    })
                    logger.debug("clarification: collected response #%d topic=%s", 
                               len(gathered_responses), prev_question.get('topic'))
                
                # Check if more questions remain
                if current_index < len(questions):
                    next_question = questions[current_index]
                    logger.debug("clarification: asking question #%d/%d", 
                               current_index + 1, len(questions))
                    is_clarifying = True
                    
                    # Prepare clarification response in final_result format
                    clarification_response = {
                        "category": clarification_context.get('category'),
                        "intent": clarification_context.get('intent', 'clarification'),
                        "cached": False,
                        "answer": next_question.get('question'),
                        "spoken_response": next_question.get('question'),
                        "recommendations": [],
                        "timings_ms": {"e2e_ms": (time.perf_counter() - t_start) * 1000},
                        "context_inherited": False,
                        "recent_category": clarification_context.get('category'),
                        "nlp_metrics": clarification_context.get('metrics', {}),
                        "tools_used": [],
                        "tool_results": [],
                        "answer_stream": [next_question.get('question')],
                        "canvas_spec": None,
                        "clarification_state": {
                            "needs_clarification": True,
                            "current_question_index": current_index + 1,
                            "total_questions": len(questions),
                            "progress": f"{current_index + 1}/{len(questions)}",
                            "gathered_responses": gathered_responses,
                            "original_query": original_query,
                            "questions": questions
                        }
                    }
                    
                    # Emit the question through callback
                    emit(next_question.get('question'))
                    
                    logger.info("req_id=%s event=clarification_question index=%d/%d", 
                              request_id, current_index + 1, len(questions))
                    return clarification_response
                
                # All questions answered - enrich query and continue with normal flow
                logger.debug("clarification: complete, gathered %d responses", len(gathered_responses))
                enriched_query = self._enrich_query_with_clarifications(original_query, gathered_responses)
                user_q = enriched_query
                clarification_context = None
                
            except Exception as e:
                logger.error("clarification: error processing context: %s", str(e))
                user_q = clarification_context.get('original_query', user_q) if clarification_context else user_q
                clarification_context = None

        # Classification
        t0 = time.perf_counter()
        true_recent_category = self.memory.get_last_user_category()
        cat, confidence, metrics = classify_category_nlp(user_q, self.memory, true_recent_category)

        intent = classify_intent(user_q)
        timings["classification_ms"] = log_stage(
            "classification",
            t0,
            category=cat,
            confidence=f"{confidence:.2f}",
            intent=intent,
            recent=true_recent_category,
        )
        
        # Check if clarification is needed (only for new queries, not during clarification)
        if not is_clarifying and self._should_clarify(cat, confidence, user_q, metrics, clarification_context):
            logger.info("req_id=%s event=clarification_needed confidence=%.2f category=%s", 
                       request_id, confidence, cat)
            
            questions = self._generate_clarifying_questions(user_q, cat, confidence, metrics, [])
            
            if questions:
                first_question = questions[0]
                logger.debug("clarification: starting with %d questions", len(questions))
                
                clarification_response = {
                    "category": cat,
                    "intent": intent,
                    "cached": False,
                    "answer": first_question.get('question'),
                    "spoken_response": first_question.get('question'),
                    "recommendations": [],
                    "timings_ms": {"e2e_ms": (time.perf_counter() - t_start) * 1000},
                    "context_inherited": False,
                    "recent_category": true_recent_category,
                    "nlp_metrics": metrics,
                    "tools_used": [],
                    "tool_results": [],
                    "answer_stream": [first_question.get('question')],
                    "canvas_spec": None,
                    "clarification_state": {
                        "needs_clarification": True,
                        "current_question_index": 1,
                        "total_questions": len(questions),
                        "progress": f"1/{len(questions)}",
                        "gathered_responses": [],
                        "original_query": user_q,
                        "questions": questions,
                        "category": cat,
                        "intent": intent,
                        "metrics": metrics
                    }
                }
                
                # Emit the question through callback
                emit(first_question.get('question'))
                
                logger.info("req_id=%s event=clarification_start total_questions=%d", 
                          request_id, len(questions))
                return clarification_response
        
        # Continue with normal flow
        context_inherited = metrics.get("context_inherited", False)
        recent_category = metrics.get("recent_category")

        t0 = time.perf_counter()
        q_emb = embed_text(user_q)
        if q_emb is not None:
            q_emb = np.array(q_emb, dtype=np.float32)
        else:
            res = openai_client.embeddings.create(input=[user_q], model=MODEL_EMBED)
            q_emb = np.array(res.data[0].embedding, dtype=np.float32)
        timings["embed_ms"] = log_stage("embedding", t0, category=cat, intent=intent, shape=q_emb.shape)

        continuation_score = metrics.get("continuation_score", 0.0)
        reuse_decision = self._select_reusable_context(
            q_emb, user_q, true_recent_category, continuation_score, cat
        )

        followup_context: Optional[CachedToolContext] = None

        if reuse_decision:
            reuse_category, _, reuse_similarity, reuse_age = reuse_decision
            logger.debug(
                "req_id=%s stage=context_reuse category=%s similarity=%.3f age=%.1fs",
                request_id,
                reuse_category,
                reuse_similarity,
                reuse_age,
            )
            cat = reuse_category
            metrics["context_inherited"] = True
            metrics["recent_category"] = reuse_category
            metrics["reuse_similarity"] = reuse_similarity
        else:
            metrics["reuse_similarity"] = 0.0
            if self._is_followup_query(user_q, continuation_score):
                preferred_categories: List[Optional[str]] = [
                    metrics.get("recent_category"),
                    recent_category,
                    self.memory.get_last_user_category(),
                    cat,
                ]
                followup_context = self._get_followup_context(preferred_categories)
                if followup_context:
                    cat = followup_context.category
                    reuse_decision = (
                        followup_context.category,
                        followup_context,
                        0.99,
                        time.time() - followup_context.timestamp,
                    )
                    metrics["context_inherited"] = True
                    metrics["recent_category"] = followup_context.category
                    metrics["reuse_similarity"] = reuse_decision[2]
                    intent = "RAG"
                    logger.debug(
                        "req_id=%s stage=context_followup category=%s products=%d",
                        request_id,
                        followup_context.category,
                        len(followup_context.recommendations),
                    )

        t0 = time.perf_counter()
        cached = self.cache.lookup(cat, q_emb)
        timings["cache_lookup_ms"] = log_stage("cache_lookup", t0, category=cat, hit=bool(cached))
        if cached:
            t_end = time.perf_counter()
            e2e_ms = (t_end - t_start) * 1000
            timings["tool_execution_ms"] = 0.0
            timings["first_token_overall_ms"] = e2e_ms
            log_stage(
                "final_response",
                t_start,
                category=cat,
                intent=intent,
                cached=True,
            )
            return {
                "category": cat,
                "intent": intent,
                "cached": True,
                "answer": cached,
                "spoken_response": cached,
                "recommendations": [],
                "timings_ms": {**timings, "e2e_ms": e2e_ms},
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "tools_used": [],
                "tool_results": [],
                "answer_stream": [cached],
                "canvas_spec": None,
            }

        st = self.memory.get(cat)
        self.memory.append_user(cat, user_q, None)

        t0 = time.perf_counter()
        last_k = self.memory.last_k_text(cat, RAW_TURNS_KEPT)
        full = self.memory.full_text(cat)
        full_tokens = token_count(full)
        turn_count = min(len(st.turns), RAW_TURNS_KEPT)
        use_summary = full_tokens >= SUMMARIZE_THRESHOLD_TOKENS or (st.rolling_summary is not None)

        summary_time_ms = 0.0
        if use_summary and not st.rolling_summary:
            st.rolling_summary, dt = summarize_text(full, budget_tokens=120, request_id=f"{request_id}-summary")
            summary_time_ms = dt * 1000
            logger.debug(
                "req_id=%s stage=summary_build category=%s summary_len=%d duration_ms=%.2f",
                request_id,
                cat,
                len(st.rolling_summary),
                summary_time_ms,
            )
        timings["summarizer_ms"] = summary_time_ms
        timings["context_build_ms"] = log_stage(
            "context_build",
            t0,
            category=cat,
            use_summary=use_summary,
            summary_present=st.rolling_summary is not None,
            turns=turn_count,
            tokens=full_tokens,
        )

        if intent == "chitchat":
            system = get_professional_system_prompt(cat)
            prompt = build_professional_answer_prompt(st.rolling_summary, last_k, user_q)
            llm_start = time.perf_counter()
            answer, gen_dt, first_latency = llm_generate(
                MODEL_SMALL,
                system,
                prompt,
                max_tokens=80,
                is_main_llm=False,
                stream_callback=emit,
                conversation_turns=st.turns,
                request_id=f"{request_id}-chitchat",
            )
            self.memory.append_assistant(cat, answer)
            self.cache.write(cat, q_emb, user_q, answer)

            gen_dt = gen_dt if gen_dt is not None else 0.0
            first_latency = first_latency if first_latency is not None else 0.0
            timings["chitchat_first_token_ms"] = first_latency * 1000
            timings["chitchat_ms"] = max(gen_dt - first_latency, 0.0) * 1000
            timings["first_token_overall_ms"] = ((llm_start - t_start) + first_latency) * 1000
            timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000
            timings.setdefault("tool_execution_ms", 0.0)
            log_stage(
                "llm_call",
                llm_start,
                model=MODEL_SMALL,
                enable_tools=False,
                tool_count=0,
                first_token_ms=round(first_latency * 1000, 1),
                generation_ms=round(timings["chitchat_ms"], 1),
                prompt_chars=len(prompt),
            )
            log_stage(
                "final_response",
                t_start,
                category=cat,
                intent=intent,
                cached=False,
            )
            return {
                "category": cat,
                "intent": intent,
                "cached": False,
                "answer": answer,
                "spoken_response": answer,
                "recommendations": [],
                "timings_ms": timings,
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "tools_used": [],
                "tool_results": [],
                "answer_stream": answer_tokens or [answer],
                "canvas_spec": None,
            }

        allow_direct_answer = False
        top_recommendations: List[Dict[str, Any]] = []
        forced_tool_result: Optional[Dict[str, Any]] = None
        enable_tools = True

        if reuse_decision:
            _, reuse_context, reuse_similarity, _ = reuse_decision
            allow_direct_answer = True
            top_recommendations = reuse_context.recommendations
            enable_tools = False
            timings["tool_execution_ms"] = 0.0
            logger.debug(
                "req_id=%s stage=reuse_cached_context category=%s similarity=%.3f products=%d",
                request_id,
                cat,
                reuse_similarity,
                len(top_recommendations),
            )
        else:
            continuation_score = metrics.get("continuation_score", 0.0)
            user_lower = user_q.lower()
            followup_signals = (
                "more about",
                "tell me more",
                "more details",
                "more detail",
                "about it",
                "about that",
                "the one",
                "same one",
                "which you",
            )
            is_followup_query = continuation_score >= 0.2 or any(sig in user_lower for sig in followup_signals)

            fallback_category = metrics.get("recent_category") or recent_category
            fallback_context = None
            if is_followup_query and fallback_category:
                fallback_context = self.memory.get_latest_tool_context(fallback_category)
                if fallback_context is None and fallback_category != cat:
                    fallback_context = self.memory.get_latest_tool_context(cat)

            if fallback_context:
                allow_direct_answer = True
                top_recommendations = fallback_context.recommendations
                enable_tools = False
                cat = fallback_context.category
                timings["tool_execution_ms"] = 0.0
                metrics["context_inherited"] = True
                metrics["recent_category"] = fallback_context.category
                logger.debug(
                    "req_id=%s stage=reuse_fallback category=%s products=%d continuation_score=%.2f",
                    request_id,
                    fallback_context.category,
                    len(top_recommendations),
                    continuation_score,
                )
            else:
                prefetch_start = time.perf_counter()
                prefetched = self._prefetch_primary_tool(cat, user_q)
                cached_flag = None
                if prefetched:
                    cached_flag = prefetched.get("result", {}).get("cached")
                timings["tool_execution_ms"] = log_stage(
                    "tool_prefetch",
                    prefetch_start,
                    success=bool(prefetched),
                    cached=cached_flag,
                )
                if prefetched:
                    forced_tool_result = prefetched
                    enable_tools = False
                    payload = prefetched.get("result", {}) or {}
                    recs = payload.get("recommendations") or []
                    if recs:
                        top_recommendations = recs
                        allow_direct_answer = True

        system = get_professional_system_prompt(cat, allow_direct_answer=allow_direct_answer)

        prompt = build_professional_answer_prompt(
            st.rolling_summary,
            last_k,
            user_q,
            product_contexts=top_recommendations if top_recommendations else None,
        )
        logger.debug(
            "req_id=%s stage=prompt_build category=%s prompt_len=%d system_len=%d",
            request_id,
            cat,
            len(prompt),
            len(system),
        )

        max_tokens = 60

        response_model = MODEL_MAIN if enable_tools else MODEL_SMALL

        llm_start = time.perf_counter()
        if forced_tool_result is None:
            answer, tool_results, total_latency, first_latency = llm_generate_with_tools(
                response_model,
                system,
                prompt,
                max_tokens=max_tokens,
                is_main_llm=enable_tools,
                category=cat,
                stream_callback=emit,
                enable_tools=enable_tools,
                conversation_turns=st.turns,
                request_id=request_id,
            )
        else:
            answer, tool_results, total_latency, first_latency = llm_generate_with_tools(
                response_model,
                system,
                prompt,
                max_tokens=max_tokens,
                is_main_llm=enable_tools,
                category=cat,
                stream_callback=emit,
                enable_tools=enable_tools,
                forced_tool_result=forced_tool_result,
                conversation_turns=st.turns,
                request_id=request_id,
            )

        logger.debug(
            "req_id=%s stage=main_llm_call category=%s tools=%d",
            request_id,
            cat,
            len(tool_results),
        )

        if enable_tools and tool_results:
            tool_output = tool_results[0].get("result", {})
            recommendations = tool_output.get("recommendations")
            if tool_output.get("success") and recommendations and not tool_output.get("from_cache"):
                self.memory.store_tool_context(
                    cat,
                    user_q,
                    q_emb.tolist(),
                    recommendations,
                    max_entries=3,
                )
                logger.debug(
                    "req_id=%s stage=store_tool_context category=%s products=%d",
                    request_id,
                    cat,
                    len(recommendations),
                )

        if top_recommendations:
            self.memory.store_tool_context(
                cat,
                user_q,
                q_emb.tolist(),
                top_recommendations,
                max_entries=3,
            )

        self.memory.append_assistant(cat, answer)
        self.cache.write(cat, q_emb, user_q, answer)
        logger.debug("req_id=%s stage=tool_results count=%d", request_id, len(tool_results))
        total_latency = total_latency if total_latency is not None else 0.0
        first_latency = first_latency if first_latency is not None else 0.0
        timings["main_llm_first_token_ms"] = first_latency * 1000
        timings["main_llm_ms"] = max(total_latency - first_latency, 0.0) * 1000
        timings["first_token_overall_ms"] = ((llm_start - t_start) + first_latency) * 1000
        timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000

        log_stage(
            "llm_call",
            llm_start,
            model=response_model,
            enable_tools=enable_tools,
            tool_count=len(tool_results),
            first_token_ms=round(first_latency * 1000, 1),
            generation_ms=round(timings["main_llm_ms"], 1),
            prompt_chars=len(prompt),
        )
        log_stage(
            "final_response",
            t_start,
            category=cat,
            intent=intent,
            tool_count=len(tool_results),
        )
        primary_tool_payload: Dict[str, Any] = {}
        if tool_results:
            primary_tool_payload = tool_results[0].get("result", {}) or {}

        recommendations: List[Dict[str, Any]] = []
        if primary_tool_payload:
            # allow both nested {result: {recommendations: [...]}} and flat recommendations key
            nested_result = primary_tool_payload.get("result", {}) or {}
            recs = nested_result.get("recommendations") or primary_tool_payload.get("recommendations")
            if isinstance(recs, list):
                recommendations = recs

        if not recommendations:
            recommendations = top_recommendations or []
        canvas_spec: Optional[Dict[str, Any]] = None
        if recommendations:
            canvas_input = {
                "recommendations": recommendations,
                "category": cat,
                "intent": intent,
            }
            canvas_spec = generate_canvas_spec(
                store_json=self.store_json,
                user_journey={},
                history=self.memory.conversation_history,
                visible_products=[],
                rag_output=canvas_input,
                user_query=user_q,
                spoken_response=answer,
            )
            if isinstance(canvas_spec, dict):
                canvas_spec.pop("speak", None)

        final_result = {
            "category": cat,
            "intent": intent,
            "cached": False,
            "answer": answer,
            "spoken_response": answer,
            "recommendations": recommendations,
            "timings_ms": timings,
            "context_inherited": context_inherited,
            "recent_category": recent_category,
            "nlp_metrics": metrics,
            "tools_used": [result["tool_name"] for result in tool_results if result.get("success")],
            "tool_results": tool_results,
            "answer_stream": answer_tokens or [answer],
            "canvas_spec": canvas_spec,
        }

        performance_profiler.record_query(user_q, final_result, model_config.get_provider(), model_config.get_main_model())

        return final_result


def _load_knowledge_base() -> tuple[List[ProductDoc], str]:
    product_json_path = os.path.join(os.path.dirname(__file__), "..", "product.json")
    product_json_path = os.path.abspath(product_json_path)
    product_docs = load_product_docs_from_json(product_json_path)
    kb_source = os.path.basename(product_json_path)
    if not product_docs:
        product_docs = create_comprehensive_knowledge_base()
        kb_source = "built-in demo dataset"
    return product_docs, kb_source


def demo():
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OpenAI API key not found!")
        print("   System will run with Ollama only (local processing)")
        print("   To enable OpenAI features: export OPENAI_API_KEY='your-api-key-here'")
        print("   Continuing with Ollama-powered operation...\n")

    index = EnhancedVectorIndex(MODEL_EMBED)
    product_docs, kb_source = _load_knowledge_base()
    index.add_product_docs(product_docs)
    index.build()

    cache = SemanticCache()
    memory = Memory()
    pipeline = EnhancedPipeline(index, cache, memory)

    print("\n" + "=" * 80)
    print("🚀 Enhanced RAG Chat - AI Sales Assistant")
    print("=" * 80)
    config_info = model_config.get_info()
    print(f"🤖 Main LLM: {config_info['current_model']} ({config_info['provider'].upper()})")
    print(f"🔍 Embeddings: {MODEL_EMBED} (OpenAI)")
    print(f"⚡ Small Tasks: {MODEL_SMALL} (OpenAI)")
    print(f"📚 Knowledge Base: {len(product_docs)} documents from {kb_source}")
    sample_titles = ", ".join(doc.title for doc in product_docs[:3])
    if sample_titles:
        print(f"🛍️ Sample products: {sample_titles}")
    print("\nCommands:")
    print("  'quit' - exit")
    print("  'help' - show examples")
    print("  'stats' - system info")
    print("  'model info' - show current model configuration")
    print("  'tools' - show available tools")
    print("  'report' - generate performance report")
    print("  'export json' - export detailed data as JSON")
    print("  'export csv' - export detailed data as CSV")
    print("  'export html' - generate HTML report file")
    print("=" * 80 + "\n")

    total_queries = 0
    total_time = 0.0
    scenarios= []


    while True:
        try:
            if scenarios:
                user_input = scenarios.pop(0)
                print(f"💬 You: {user_input}")
            else:
                user_input = input("💬 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"quit", "exit"}:
            print("👋 Goodbye!")
            break
        if cmd == "help":
            print("Examples:\n - Recommend a running shoe for daily training\n - Compare Nike Pegasus 40 vs Adidas Boston 12\n - Do you have a serum for oily skin?\n - Check inventory for size 10")
            continue
        if cmd == "stats":
            info = model_config.get_info()
            print(f"🤖 Main LLM: {info['current_model']} ({info['provider']})")
            print(f"🔍 KB documents: {len(product_docs)}")
            continue
        if cmd.startswith("switch openai"):
            print("Model switching is disabled in this version.")
            continue
        if cmd.startswith("switch ollama"):
            print("Model switching is disabled in this version.")
            continue
        if cmd == "model info":
            print(model_config.get_info())
            continue
        if cmd == "tools":
            available = tool_registry.get_all_tools()
            print("🔧 Available tools:")
            for tool in available:
                schema = tool.get_schema()["function"]
                print(f" - {schema['name']}: {schema['description']}")
            continue
        if cmd.startswith("export "):
            export_format = cmd.split(maxsplit=1)[1]
            data = performance_profiler.export_detailed_data(export_format)
            filename = f"pipeline_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{export_format}"
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(data)
                print(f"✅ Exported {export_format.upper()} data to {filename}")
            except Exception as exc:
                print(f"❌ Export failed: {exc}")
            continue
        if cmd == "report":
            report = performance_profiler.generate_performance_report()
            if "error" in report:
                print(f"❌ {report['error']}")
                continue
            summary = report["executive_summary"]
            print(f"📊 Processed {summary['total_queries_processed']} queries")
            print(f"✅ Success rate: {summary['success_rate_percent']}% | Cache hit rate: {summary['cache_hit_rate_percent']}%")
            print(f"⚡ Avg response time: {summary['average_response_time_ms']}ms")
            html_content = performance_profiler.generate_html_report(report)
            filename = f"final_rag_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(html_content)
            print(f"📝 Saved HTML report to {filename}")
            continue

        t0 = time.perf_counter()
        out = pipeline.handle(user_input)
        total_time += (time.perf_counter() - t0) * 1000
        total_queries += 1

        timings = out.get("timings_ms", {})
        provider = model_config.get_provider()
        model_name = model_config.get_main_model()

        print("=" * 80)
        print(f"🔍 Processing: {user_input}")
        print(f"-- Category: {out.get('category')} | Intent: {out.get('intent')} | Cached: {out.get('cached')} | NLP: conf={out.get('nlp_metrics', {}).get('confidence', 0):.2f}")
        if "tools_used" in out:
            print(f"-- Tools Used: {out['tools_used']}")
        if "answer_stream" in out:
            print(f"-- Answer Stream: {out['answer_stream']}")

        print()
        print(f"🤖 Assistant: {out.get('answer')}")
        print()
        if "canvas_spec" in out:
            print("🎨 Canvas Specification:")
            print(json.dumps(out["canvas_spec"], indent=2))
        print()
        print("⏱️  Timing Breakdown:")
        for key, value in timings.items():
            print(f"   {key:22s} {value:7.1f} ms")
        print("=" * 80)

        performance_profiler.record_query(user_input, out, provider, model_name)

    if total_queries:
        print("\n📈 Session Summary:")
        print(f"   Queries processed: {total_queries}")
        print(f"   Avg latency: {total_time / total_queries:.1f} ms")


__all__ = ["EnhancedPipeline", "demo"]
