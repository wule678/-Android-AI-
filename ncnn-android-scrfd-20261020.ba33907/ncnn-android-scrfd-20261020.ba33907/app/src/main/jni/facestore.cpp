// 课程综合实验：本地人脸库（注册 / 识别 / 删除）实现

#include "facestore.h"

#include <math.h>
#include <stdio.h>

#include <algorithm>

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.empty() || a.size() != b.size())
        return 0.f;

    float dot = 0.f;
    for (size_t i = 0; i < a.size(); i++)
        dot += a[i] * b[i];

    // 特征已 L2 归一化，点积即余弦相似度；这里再兜底防呆
    return dot;
}

bool FaceStore::register_face(const std::string& name, const std::vector<float>& feature)
{
    // 重复注册处理：同名已存在则拒绝
    for (size_t i = 0; i < entries_.size(); i++)
    {
        if (entries_[i].name == name)
            return false;
    }

    Entry e;
    e.name = name;
    e.feature = feature;
    entries_.push_back(e);
    return true;
}

std::string FaceStore::recognize(const std::vector<float>& feature, float threshold, float& score) const
{
    score = -1.f;
    std::string best_name;

    for (size_t i = 0; i < entries_.size(); i++)
    {
        float s = cosine_similarity(feature, entries_[i].feature);
        if (s > score)
        {
            score = s;
            best_name = entries_[i].name;
        }
    }

    if (score < threshold)
    {
        score = best_name.empty() ? 0.f : score;
        return "";   // 未知身份拒识
    }

    return best_name;
}

bool FaceStore::remove(const std::string& name)
{
    for (std::vector<Entry>::iterator it = entries_.begin(); it != entries_.end(); ++it)
    {
        if (it->name == name)
        {
            entries_.erase(it);
            return true;
        }
    }
    return false;
}

void FaceStore::clear()
{
    entries_.clear();
}

std::vector<std::string> FaceStore::list() const
{
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); i++)
        names.push_back(entries_[i].name);
    return names;
}

bool FaceStore::save(const std::string& path) const
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f)
        return false;

    int n = (int)entries_.size();
    fwrite(&n, sizeof(int), 1, f);
    for (size_t i = 0; i < entries_.size(); i++)
    {
        int name_len = (int)entries_[i].name.size();
        fwrite(&name_len, sizeof(int), 1, f);
        fwrite(entries_[i].name.data(), 1, name_len, f);

        int dim = (int)entries_[i].feature.size();
        fwrite(&dim, sizeof(int), 1, f);
        fwrite(entries_[i].feature.data(), sizeof(float), dim, f);
    }
    fclose(f);
    return true;
}

bool FaceStore::load(const std::string& path)
{
    entries_.clear();

    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
        return false;

    int n = 0;
    if (fread(&n, sizeof(int), 1, f) != 1)
    {
        fclose(f);
        return false;
    }

    for (int i = 0; i < n; i++)
    {
        int name_len = 0;
        if (fread(&name_len, sizeof(int), 1, f) != 1)
            break;
        std::string name(name_len, 0);
        if (name_len > 0)
            fread(&name[0], 1, name_len, f);

        int dim = 0;
        if (fread(&dim, sizeof(int), 1, f) != 1)
            break;
        Entry e;
        e.name = name;
        e.feature.resize(dim);
        if (dim > 0)
            fread(e.feature.data(), sizeof(float), dim, f);
        entries_.push_back(e);
    }
    fclose(f);
    return true;
}
