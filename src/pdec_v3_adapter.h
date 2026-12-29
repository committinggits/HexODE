#pragma once
// Adapter connecting pdec3fast::PdecV3FastEvaluator into arena.cpp (thread-safe shared model cache).
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "eval_api.h"
#include "pdec_v3_fast.h"

namespace hexm {

inline std::shared_ptr<const pdec3fast::FastModelData> GetSharedPdecV3Model(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, std::shared_ptr<const pdec3fast::FastModelData>> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(path);
  if (it != cache.end()) return it->second;
  auto fm = std::make_shared<pdec3fast::FastModelData>();
  fm->Load(path, kS, kS);
  cache[path] = fm;
  return fm;
}

inline std::unique_ptr<IEvaluator> MakePdecV3Evaluator(const std::string& path, const std::string& label,
                                                       int k_pde, int k_cat, int K_pde, int K_cat) {
  return std::make_unique<pdec3fast::PdecV3FastEvaluator>(GetSharedPdecV3Model(path), label, k_pde, k_cat, K_pde, K_cat);
}

}  // namespace hexm
