from pathlib import Path
p = Path(r'exact-runtime-prototype/vulkan_device_local_cross_dispatch_sync_probe.cpp')
s = p.read_text(encoding='utf-8')
def rep(old, new, count=1):
    global s
    if s.count(old) < count:
        raise SystemExit(f'missing replacement ({s.count(old)}): {old[:100]!r}')
    s = s.replace(old, new, count)
rep('''            layer_router_payloads.push_back(std::move(binding));
        }
        const int payload_manifest_marker_index''', '''            layer_router_payloads.push_back(std::move(binding));
        }
        std::vector<uint32_t> full_layer_ids;
        for(int i=1;i<argc;++i) {
            if(std::string(argv[i])!="--layer-full") continue;
            if(i+1>=argc) throw std::runtime_error("--layer-full requires a layer");
            size_t consumed=0;
            const unsigned long parsed=std::stoul(argv[i+1],&consumed,10);
            if(consumed!=std::strlen(argv[i+1]) || parsed>69ul)
                throw std::runtime_error("--layer-full layer outside [0,69]");
            full_layer_ids.push_back(static_cast<uint32_t>(parsed));
        }
        const int payload_manifest_marker_index''')
rep('''        for(size_t i=0;i<attention_tail_payloads.size();++i) {
            const uint32_t expected=2u+static_cast<uint32_t>(i);
            if(attention_tail_payloads[i].layer_idx!=expected)
                throw std::runtime_error("attention-tail layers must be one contiguous chain starting at layer 2");
        }
        auto tail_for_layer''', '''        for(size_t i=0;i<attention_tail_payloads.size();++i) {
            const uint32_t expected=2u+static_cast<uint32_t>(i);
            if(attention_tail_payloads[i].layer_idx!=expected)
                throw std::runtime_error("attention-tail layers must be one contiguous chain starting at layer 2");
        }
        if(full_layer_ids.size()>1u)
            throw std::runtime_error("--layer-full accepts exactly one bounded layer");
        const bool full_layer_bound=!full_layer_ids.empty();
        const uint32_t full_layer_id=full_layer_bound ? full_layer_ids.front() : UINT32_MAX;
        if(full_layer_bound) {
            if(std::find_if(attention_tail_payloads.begin(),attention_tail_payloads.end(),[&](const auto& p){ return p.layer_idx==full_layer_id; })==attention_tail_payloads.end())
                throw std::runtime_error("--layer-full requires matching attention payloads");
            if(std::find_if(layer_router_payloads.begin(),layer_router_payloads.end(),[&](const auto& p){ return p.layer_idx==full_layer_id; })==layer_router_payloads.end())
                throw std::runtime_error("--layer-full requires matching router payload");
            const LayerConfigV1& full_config=layer_table.layers.at(full_layer_id);
            if(full_config.mlp_kind!="routed_moe" || full_config.experts!=384u || full_config.top_k!=8u)
                throw std::runtime_error("--layer-full requires a routed 384-expert layer");
            if(full_layer_id<2u || full_layer_id!=attention_tail_payloads.back().layer_idx)
                throw std::runtime_error("bounded full-layer gate must close the final requested SWA layer");
        }
        auto tail_for_layer''')
rep('''            entry.post_norm_output_staging=&storage.post_norm_output_staging;
            entry.device_bound=true;
        }
        auto write_attention_tail_descriptors''', '''            entry.post_norm_output_staging=&storage.post_norm_output_staging;
            entry.device_bound=true;
            if(full_layer_bound && layer==full_layer_id) {
                entry.mlp_stage_bound=true;
                entry.page_stage_bound=true;
            }
        }
        auto write_attention_tail_descriptors''')
rep('''            if(mode==LayerExecutionModeV1::FullLayer) {
                if(!stage.full_layer_ready())
                    throw std::runtime_error("full-layer mode requires bound MLP and page stages at layer "+std::to_string(config.layer));
                // The full-layer body is deliberately not allowed to fall
                // through to the attention-tail implementation.  It will be
                // enabled only when the layer's MLP/page executor is attached
                // to this same entry.
                throw std::runtime_error("full-layer executor body is not bound at layer "+std::to_string(config.layer));
            }''', '''            if(mode==LayerExecutionModeV1::FullLayer) {
                if(!stage.full_layer_ready() || config.mlp_kind!="routed_moe" || config.attention_kind!="sliding_window")
                    throw std::runtime_error("full-layer mode requires a bound routed SWA layer at layer "+std::to_string(config.layer));
                return;
            }''')
rep('''             const LayerConfigV1& config=*step.config;
             if(config.executor_variant!="swa_moe" || config.attention_kind!="sliding_window" || config.window==0u || !config.sink_bias || !std::isfinite(config.rope_theta))
                 throw std::runtime_error("record_layer_step requires a canonical SWA layer row");
             const AttentionLayerHostPayloadV1& host=*stage.host_payload;''', '''             const LayerConfigV1& config=*step.config;
             if(mode==LayerExecutionModeV1::AttentionTail && (config.executor_variant!="swa_moe" || config.attention_kind!="sliding_window" || config.window==0u || !config.sink_bias || !std::isfinite(config.rope_theta)))
                 throw std::runtime_error("record_layer_step requires a canonical SWA layer row");
             if(mode==LayerExecutionModeV1::FullLayer && (config.mlp_kind!="routed_moe" || config.attention_kind!="sliding_window" || config.window==0u || !config.sink_bias || !std::isfinite(config.rope_theta)))
                 throw std::runtime_error("record_layer_step full-layer row is not canonical");
             const AttentionLayerHostPayloadV1& host=*stage.host_payload;''')
rep('''             load_staging(7,*stage.sink_staging);
             const uint32_t predecessor_layer''', '''             load_staging(7,*stage.sink_staging);
             if(mode==LayerExecutionModeV1::FullLayer) {
                 if(stage.router_payload==nullptr || stage.router_payload->paths[0].empty() || stage.router_payload->paths[1].empty())
                     throw std::runtime_error("full-layer router payload is missing at layer "+std::to_string(step.layer_idx));
                 const std::vector<uint8_t> router_payload=read_file(stage.router_payload->paths[0]);
                 const std::vector<uint8_t> correction_payload=read_file(stage.router_payload->paths[1]);
                 if(router_payload.size()!=router_weight_bytes || correction_payload.size()!=router_correction_bytes)
                     throw std::runtime_error("full-layer router payload geometry mismatch at layer "+std::to_string(step.layer_idx));
                 router_ws.upload(router_payload);
                 correction_s.upload(correction_payload);
             }
             const uint32_t predecessor_layer''')
rep('''             if(initialize_kv_state){ add_pre(*stage.key_ring); add_pre(*stage.value_ring); add_pre(*stage.ring_meta); }
             vkCmdPipelineBarrier''', '''             if(initialize_kv_state){ add_pre(*stage.key_ring); add_pre(*stage.value_ring); add_pre(*stage.ring_meta); }
             if(mode==LayerExecutionModeV1::FullLayer) { add_pre(router_w); add_pre(l1_correction); }
             vkCmdPipelineBarrier''')
rep('''             if(initialize_kv_state){ copy_payload(*stage.key_ring_zero_staging,*stage.key_ring); copy_payload(*stage.value_ring_zero_staging,*stage.value_ring); copy_payload(*stage.ring_meta_zero_staging,*stage.ring_meta); }
             std::vector<VkBufferMemoryBarrier> ready;''', '''             if(initialize_kv_state){ copy_payload(*stage.key_ring_zero_staging,*stage.key_ring); copy_payload(*stage.value_ring_zero_staging,*stage.value_ring); copy_payload(*stage.ring_meta_zero_staging,*stage.ring_meta); }
             if(mode==LayerExecutionModeV1::FullLayer) { copy_payload(router_ws,router_w); copy_payload(correction_s,l1_correction); }
             std::vector<VkBufferMemoryBarrier> ready;''')
rep('''             if(initialize_kv_state){ add_ready(*stage.key_ring); add_ready(*stage.value_ring); add_ready(*stage.ring_meta); }
             if(snapshot_layer1){''', '''             if(initialize_kv_state){ add_ready(*stage.key_ring); add_ready(*stage.value_ring); add_ready(*stage.ring_meta); }
             if(mode==LayerExecutionModeV1::FullLayer) { add_ready(router_w); add_ready(l1_correction); }
             if(snapshot_layer1){''')
rep('''              add_reuse(layer1_normed_bf16); add_reuse(qkv_out); add_reuse(*stage.rotated_qkv);''', '''              add_reuse(layer1_normed_bf16); add_reuse(qkv_out); add_reuse(router_logits); add_reuse(router_topk_indices); add_reuse(router_topk_weights); add_reuse(*stage.rotated_qkv);''')
rep('''              bind_dispatch(post_apply,(*stage.sets)[7],apply_shape,6,(T*((H+1u)/2u)+63u)/64u); compute_barrier(post_norm);
              VkBufferMemoryBarrier hidden_commit_barriers[2]{};''', '''              bind_dispatch(post_apply,(*stage.sets)[7],apply_shape,6,(T*((H+1u)/2u)+63u)/64u); compute_barrier(post_norm);
              if(mode==LayerExecutionModeV1::FullLayer) {
                  const uint32_t topk_shape[6]={384u,H,8u,H/2u,H/2u,0u};
                  bind_dispatch(router_topk,sets[30],topk_shape,6,1u);
                  compute_barrier(router_logits);
                  compute_barrier(router_topk_indices);
                  compute_barrier(router_topk_weights);
                  const uint32_t page_manager_pc[8]={config.top_k,config.experts,step.layer_idx,job_position,config.top_k,active_generation,0u,0u};
                  bind_dispatch(page_manager,page_manager_set,page_manager_pc,8,1u);
                  compute_barrier(resident_page_requests);
                  VkBufferMemoryBarrier stage_out{};
                  barrier(stage_out,post_norm.b,post_norm.bytes,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
                  vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&stage_out,0,nullptr);
                  cpbuf(cb,post_norm,*stage.post_norm_output_staging);
                  return;
              }
              VkBufferMemoryBarrier hidden_commit_barriers[2]{};''')
rep('''                 validate_layer_execution_mode(stage,mode);
                 record_layer_step(job_position,stage,mode,snapshot_layer1,initialize_kv_state.at(layer_id));''', '''                 const LayerExecutionModeV1 stage_mode=(full_layer_bound && layer_id==full_layer_id) ? LayerExecutionModeV1::FullLayer : mode;
                 validate_layer_execution_mode(stage,stage_mode);
                 record_layer_step(job_position,stage,stage_mode,snapshot_layer1,initialize_kv_state.at(layer_id));''')
rep('''             record_layer1_tail(job_position,include_expert);
             if(include_expert) record_ordered_layer_steps(job_position,initialize_kv_state,LayerExecutionModeV1::AttentionTail);''', '''             record_layer1_tail(job_position,include_expert || full_layer_bound);
             if(include_expert || full_layer_bound) record_ordered_layer_steps(job_position,initialize_kv_state,LayerExecutionModeV1::AttentionTail);''')
rep('''              record_moe_expert_suffix(resume_step,resume_layer,resume_binding.hidden_output_slot);
              if(!ordered_layer_steps.empty()) record_ordered_layer_steps(job_position,initialize_kv_state,LayerExecutionModeV1::AttentionTail);''', '''              record_moe_expert_suffix(resume_step,resume_layer,resume_binding.hidden_output_slot);
              if(!full_layer_bound && !ordered_layer_steps.empty()) record_ordered_layer_steps(job_position,initialize_kv_state,LayerExecutionModeV1::AttentionTail);''')
# Initial resident phase now executes Layer1 suffix plus the requested full-layer route/page phase.
rep('''                  record_job(job_position,initialize_kv_state,false);
                  submit_wait();''', '''                  record_job(job_position,initialize_kv_state,full_layer_bound);
                  submit_wait();''')
rep('''                  record_job_resume(job_position,initialize_kv_state,
                                    layer_table.layers.at(active_layer),
                                    layer_step_bindings.at(active_layer));''', '''                  const uint32_t resume_layer=full_layer_bound ? full_layer_id : active_layer;
                  record_job_resume(job_position,initialize_kv_state,
                                    layer_table.layers.at(resume_layer),
                                    layer_step_bindings.at(resume_layer));''')
# Derive pending identity from the actual GPU request record rather than active_layer.
old='''                      if(requested_count!=0u) {
                          pending_page_resume.active=true;
                          pending_page_resume.committed=false;
                          pending_page_resume.layer_id=active_layer;
                          pending_page_resume.job_position=job_position;
                          pending_page_resume.initialize_kv_state=initialize_kv_state.at(active_layer);
                          std::cout << "RESULT " << job_id << " 0 1 0 0 page_pause=1 expert_done=0"
                                    << " device_local_cross_dispatch_sync=1 page_request_layer=" << active_layer
                                    << " page_request_count=" << requested_count << " runtime_ready=0\\n" << std::flush;
                          continue;
                      }'''
new='''                      if(requested_count!=0u) {
                          uint32_t requested_layer=UINT32_MAX;
                          for(uint32_t i=0;i<8u;i++) if(requests[i].status==1u) {
                              if(requested_layer==UINT32_MAX) requested_layer=requests[i].layer;
                              else if(requested_layer!=requests[i].layer) throw std::runtime_error("page request contains multiple layer identities");
                          }
                          if(requested_layer==UINT32_MAX || requested_layer>=layer_step_bindings.size()) throw std::runtime_error("page request layer identity missing");
                          pending_page_resume.active=true;
                          pending_page_resume.committed=false;
                          pending_page_resume.layer_id=requested_layer;
                          pending_page_resume.job_position=job_position;
                          pending_page_resume.initialize_kv_state=initialize_kv_state.at(requested_layer);
                          std::cout << "RESULT " << job_id << " 0 1 0 0 page_pause=1 expert_done=0"
                                    << " device_local_cross_dispatch_sync=1 page_request_layer=" << requested_layer
                                    << " page_request_count=" << requested_count << " runtime_ready=0\\n" << std::flush;
                          continue;
                      }'''
if old not in s:
    raise SystemExit('missing resident page block')
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8',newline='')