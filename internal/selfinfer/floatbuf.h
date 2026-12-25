#ifndef MYAGENT_SELFINFER_FLOATBUF_H
#define MYAGENT_SELFINFER_FLOATBUF_H

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace selfinfer {

// ---------------------------------------------------------------------------
// FloatBuf - minimal drop-in replacement for std::vector<float> used by the
//            selfinfer engine for tensor output buffers.
//
// WHY: std::vector<float>::resize(n) value-initialises the new elements, i.e.
//      libstdc++ memsets the whole buffer. The engine overwrites every element
//      right after acquiring the buffer, so that memset is pure waste
//      (~21 GB of write traffic on the hot batch).
//
// THE ONE INTENTIONAL DIFFERENCE:
//      resize(n) NEVER zero-fills. Growing reallocates (malloc + memcpy of the
//      existing content) and leaves the region [old_size, n) uninitialised.
//      Shrinking only lowers the size; the bytes stay in the allocation.
//
//      => Callers MUST fully overwrite the buffer after resize().
//
// EVERYTHING ELSE MATCHES std::vector<float>:
//      - clear() sets size to 0 but KEEPS the capacity (memory is retained)
//      - copy construction / assignment is a deep copy
//      - move construction / assignment steals the buffer, source becomes empty
//      - swap() exchanges the buffers in O(1)
//      - data()/size()/capacity()/empty()/begin()/end()/operator[] as usual
//
// MEMORY OWNERSHIP:
//      The buffer is malloc'd and free()d in the destructor. To release the
//      memory back to the OS use release() (or the vector idiom
//      "FloatBuf().swap(t.f)", which also works).
// ---------------------------------------------------------------------------
class FloatBuf {
public:
    using value_type = float;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = float&;
    using const_reference = const float&;
    using pointer = float*;
    using const_pointer = const float*;
    using iterator = float*;
    using const_iterator = const float*;

    // ----- construction / destruction -------------------------------------
    FloatBuf() noexcept : data_(nullptr), size_(0), cap_(0) {}

    // n elements, NOT initialised (no memset) - see the note above.
    explicit FloatBuf(size_type n) : data_(nullptr), size_(0), cap_(0) { resize(n); }

    // n elements, each set to value.
    FloatBuf(size_type n, float value) : data_(nullptr), size_(0), cap_(0) {
        resize(n);
        if (size_) std::fill(data_, data_ + size_, value);
    }

    // copy of an external range
    FloatBuf(const float* src, size_type n) : data_(nullptr), size_(0), cap_(0) {
        assign(src, n);
    }

    // copy of a std::vector<float> (copy assignment from a vector is provided
    // as well, so "t.f = someStdVector;" keeps working).
    explicit FloatBuf(const std::vector<float>& v) : data_(nullptr), size_(0), cap_(0) {
        assign(v);
    }

    FloatBuf(const FloatBuf& o) : data_(nullptr), size_(0), cap_(0) {
        if (o.size_) {
            allocate(o.size_);
            std::memcpy(data_, o.data_, o.size_ * sizeof(float));
            size_ = o.size_;
        }
    }

    FloatBuf(FloatBuf&& o) noexcept : data_(o.data_), size_(o.size_), cap_(o.cap_) {
        o.data_ = nullptr; o.size_ = 0; o.cap_ = 0;
    }

    ~FloatBuf() { std::free(data_); }

    // ----- assignment -----------------------------------------------------
    FloatBuf& operator=(const FloatBuf& o) {
        if (this == &o) return *this;
        if (o.size_ > cap_) {
            // grow_to() only preserves *this* buffer's content; the source
            // elements must still be copied in below.
            grow_to(o.size_);
        }
        if (o.size_ && o.data_ != data_) {
            std::memcpy(data_, o.data_, o.size_ * sizeof(float));
        }
        size_ = o.size_;
        return *this;
    }

    FloatBuf& operator=(FloatBuf&& o) noexcept {
        if (this == &o) return *this;      // guard against self-move
        std::free(data_);
        data_ = o.data_; size_ = o.size_; cap_ = o.cap_;
        o.data_ = nullptr; o.size_ = 0; o.cap_ = 0;
        return *this;
    }

    // copy assignment from a std::vector<float> (used by the weight loader).
    FloatBuf& operator=(const std::vector<float>& v) { assign(v); return *this; }

    // ----- capacity -------------------------------------------------------
    size_type size() const noexcept { return size_; }
    size_type capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }

    // Drops the elements but KEEPS the allocation (std::vector semantics).
    // The engine relies on this: it clears a tensor and then inspects
    // capacity() to decide whether the buffer can go back into the pool.
    void clear() noexcept { size_ = 0; }

    // Frees the memory and returns to the empty state (capacity 0).
    void release() noexcept {
        std::free(data_);
        data_ = nullptr; size_ = 0; cap_ = 0;
    }

    // ----- element access -------------------------------------------------
    pointer data() noexcept { return data_; }
    const_pointer data() const noexcept { return data_; }

    reference operator[](size_type i) noexcept { return data_[i]; }
    const_reference operator[](size_type i) const noexcept { return data_[i]; }

    reference at(size_type i) {
        if (i >= size_) throw std::out_of_range("FloatBuf::at: index out of range");
        return data_[i];
    }
    const_reference at(size_type i) const {
        if (i >= size_) throw std::out_of_range("FloatBuf::at: index out of range");
        return data_[i];
    }

    reference front() noexcept { return data_[0]; }
    const_reference front() const noexcept { return data_[0]; }
    reference back() noexcept { return data_[size_ - 1]; }
    const_reference back() const noexcept { return data_[size_ - 1]; }

    // ----- iterators ------------------------------------------------------
    iterator begin() noexcept { return data_; }
    iterator end() noexcept { return data_ + size_; }
    const_iterator begin() const noexcept { return data_; }
    const_iterator end() const noexcept { return data_ + size_; }
    const_iterator cbegin() const noexcept { return data_; }
    const_iterator cend() const noexcept { return data_ + size_; }

    // ----- resize / reserve ------------------------------------------------
    // GROWS WITHOUT ZERO-FILLING. Shrinking only changes the size.
    void resize(size_type n) {
        if (n <= size_) { size_ = n; return; }   // shrink: size only
        if (n > cap_) grow_to(n);                // realloc: malloc + memcpy, no memset
        size_ = n;
    }

    // Grows the capacity to at least n (exact allocation, like std::vector).
    // Existing content is preserved, the new bytes are NOT initialised.
    void reserve(size_type n) {
        if (n <= cap_) return;
        grow_to(n);
    }

    // Releases the unused tail (capacity becomes size). Never shrinks below size.
    void shrink_to_fit() {
        if (cap_ == size_) return;
        if (size_ == 0) { release(); return; }
        float* p = static_cast<float*>(std::malloc(size_ * sizeof(float)));
        if (!p) throw std::bad_alloc();
        std::memcpy(p, data_, size_ * sizeof(float));
        std::free(data_);
        data_ = p; cap_ = size_;
    }

    // ----- bulk assignment --------------------------------------------------
    void assign(const float* src, size_type n) {
        if (n == 0) { size_ = 0; return; }
        if (n > cap_) grow_to(n);
        if (src != data_) std::memcpy(data_, src, n * sizeof(float));
        size_ = n;
    }

    void assign(const std::vector<float>& v) {
        if (v.empty()) { size_ = 0; return; }
        assign(v.data(), v.size());
    }

    // ----- swap -------------------------------------------------------------
    void swap(FloatBuf& o) noexcept {
        float* d = data_;
        size_type s = size_, c = cap_;
        data_ = o.data_; size_ = o.size_; cap_ = o.cap_;
        o.data_ = d; o.size_ = s; o.cap_ = c;
    }

    // ----- interop ----------------------------------------------------------
    std::vector<float> toVector() const {
        return std::vector<float>(data_, data_ + size_);
    }

private:
    pointer data_;
    size_type size_;
    size_type cap_;

    // Allocates a new buffer of newCap elements, copies the live content
    // across and frees the old one. The new bytes are left uninitialised.
    void grow_to(size_type newCap) {
        size_type want = newCap;
        if (cap_ != 0) {
            // geometric growth (1.5x) to avoid allocating a huge block for a
            // slightly larger request; never smaller than requested.
            size_type grown = cap_ + (cap_ >> 1);
            if (grown > want) want = grown;
            if (grown < cap_) want = newCap;      // overflow guard
        }
        float* p = static_cast<float*>(std::malloc(want * sizeof(float)));
        if (!p) throw std::bad_alloc();
        if (size_) std::memcpy(p, data_, size_ * sizeof(float));
        std::free(data_);
        data_ = p;
        cap_ = want;
    }

    // Allocates exactly n elements (used by the copy constructor).
    void allocate(size_type n) {
        float* p = static_cast<float*>(std::malloc(n * sizeof(float)));
        if (!p) throw std::bad_alloc();
        data_ = p;
        cap_ = n;
    }
};

inline void swap(FloatBuf& a, FloatBuf& b) noexcept { a.swap(b); }

}  // namespace selfinfer

#endif  // MYAGENT_SELFINFER_FLOATBUF_H
