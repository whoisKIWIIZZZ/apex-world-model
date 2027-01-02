// 离屏呈现 Vulkan layer：用普通图像代替 swapchain，把每帧写进共享内存。
// 另含两处 NVIDIA 535 规避：展开会挂起 GPU 的间接绘制；管线创建遇到瞬时显存不足时重试。
// 用途：无显示器的 Linux 主机上运行 Wine/vkd3d-proton 程序并直接取帧。
// 环境变量 OFFSCREEN_FRAMES 是共享内存文件路径，布局见 struct header 和 frames_shm.py。
// 以 / 结尾时视为目录，文件名取程序所在目录名，例如 C:\Games\client-2\x.exe 写入 client-2.shm。
// Wine 不会把 Windows 子进程新增的环境变量传给 Unix 侧，多开时只能这样区分。
#define _GNU_SOURCE
#define VK_USE_PLATFORM_WAYLAND_KHR
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
struct wl_display;
struct wl_surface;
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#define EXPORT __attribute__((visibility("default")))
#define MAX_IMAGES 8
#define SLOTS 4
#define HEADER 4096
#define SLOT_BYTES (2560u * 1440u * 4u)
#define LOG(...) (fprintf(stderr, "[offscreen] " __VA_ARGS__), fputc('\n', stderr))
#define KEY(h) (*(void **)(h))

struct slot_info { _Atomic uint64_t begin, end; uint64_t time_ns; uint32_t width, height, stride, format; };
struct header {
    char magic[8]; // "OFFSCRN1"
    uint32_t slots, slot_bytes, data_offset, pid;
    _Atomic uint64_t latest; // 最新完整帧序号，从 1 开始；位于 latest % slots
    struct slot_info slot[SLOTS];
};

struct instance {
    void *key; VkInstance handle; PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkGetPhysicalDeviceMemoryProperties MemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties QueueFamilies;
    PFN_vkEnumerateDeviceExtensionProperties DeviceExtensions;
    struct instance *next;
};
#define DEVICE_FUNCS(X) X(DestroyDevice) X(GetDeviceQueue) X(QueueSubmit) X(CreateImage) X(DestroyImage) \
    X(GetImageMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindImageMemory) X(CreateBuffer) X(DestroyBuffer) \
    X(GetBufferMemoryRequirements) X(BindBufferMemory) X(MapMemory) X(CreateCommandPool) X(DestroyCommandPool) \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdPipelineBarrier) X(CmdCopyImageToBuffer) \
    X(CreateFence) X(DestroyFence) X(WaitForFences) X(ResetFences) X(CreateGraphicsPipelines) X(CreateComputePipelines) X(DestroyPipeline) \
    X(CreateIndirectCommandsLayoutNV) X(DestroyIndirectCommandsLayoutNV) X(CmdExecuteGeneratedCommandsNV) X(CmdBindIndexBuffer) X(CmdDrawIndexed) X(BindBufferMemory2) X(GetBufferDeviceAddress)
struct device {
    void *key; VkDevice handle; PFN_vkGetDeviceProcAddr gdpa; PFN_vkSetDeviceLoaderData loader_data;
    VkPhysicalDeviceMemoryProperties memory; VkQueue signal_queue; pthread_mutex_t signal_lock;
    struct { VkQueue queue; uint32_t family; } queues[64]; unsigned queue_count;
#define X(n) PFN_vk##n n;
    DEVICE_FUNCS(X)
#undef X
    struct device *next;
};
enum state { FREE, ACQUIRED, PENDING };
struct image {
    VkImage image; VkDeviceMemory memory; VkBuffer buffer; VkDeviceMemory host; void *map;
    VkCommandPool pool; VkCommandBuffer cmd; uint32_t family; VkFence fence; enum state state; uint64_t order;
};
struct swapchain {
    struct device *dev; VkExtent2D extent; VkFormat format; uint32_t count, cursor; struct image images[MAX_IMAGES];
    pthread_mutex_t lock; pthread_cond_t changed; pthread_t worker; int stopping, started; uint64_t presents;
};

static pthread_mutex_t registry = PTHREAD_MUTEX_INITIALIZER;
static struct instance *instances;
static struct device *_Atomic devices; // 查找不加锁：录制线程每次绘制都要查，抢锁会让它们互相等待
static pthread_mutex_t frame_lock = PTHREAD_MUTEX_INITIALIZER;
static struct header *frames;
static uint64_t sequence;

static struct instance *find_instance(void *h) {
    pthread_mutex_lock(&registry);
    struct instance *i = instances;
    while (i && i->key != KEY(h)) i = i->next;
    pthread_mutex_unlock(&registry);
    return i;
}
static struct device *find_device(void *h) {
    struct device *d = atomic_load_explicit(&devices, memory_order_acquire);
    while (d && d->key != KEY(h)) d = d->next;
    return d;
}
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }

static void client_name(char *out, size_t size) {
    char line[1024] = {0};
    int fd = open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);
    ssize_t n = fd < 0 ? 0 : read(fd, line, sizeof line - 1);
    if (fd >= 0) close(fd);
    char *end = n > 0 ? strstr(line, ".exe") : NULL, *last = NULL, *previous = NULL;
    for (char *p = line; end && p < end; p++) if (*p == '\\' || *p == '/') { previous = last; last = p; }
    if (previous) snprintf(out, size, "%.*s", (int)(last - previous - 1), previous + 1);
    else snprintf(out, size, "pid-%d", (int)getpid());
}
static void open_frames(void) {
    const char *path = getenv("OFFSCREEN_FRAMES");
    char name[256], full[1024];
    if (frames || !path || !*path) return;
    if (path[strlen(path) - 1] == '/') {
        client_name(name, sizeof name);
        snprintf(full, sizeof full, "%s%s.shm", path, name);
        path = full;
    }
    size_t size = HEADER + (size_t)SLOTS * SLOT_BYTES;
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0 || ftruncate(fd, size)) { LOG("cannot open %s", path); if (fd >= 0) close(fd); return; }
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { LOG("mmap failed"); return; }
    struct header *h = p;
    memset(h, 0, HEADER);
    h->slots = SLOTS; h->slot_bytes = SLOT_BYTES; h->data_offset = HEADER; h->pid = getpid();
    atomic_thread_fence(memory_order_release);
    memcpy(h->magic, "OFFSCRN1", 8);
    frames = h;
}
static void publish(struct swapchain *s, const void *pixels) {
    uint32_t stride = s->extent.width * 4;
    size_t bytes = (size_t)stride * s->extent.height;
    pthread_mutex_lock(&frame_lock);
    open_frames();
    if (frames && bytes <= SLOT_BYTES) {
        uint64_t n = ++sequence;
        struct slot_info *i = &frames->slot[n % SLOTS];
        // begin != end 表示正在写；读者拷贝前后都要核对序号。
        atomic_store(&i->begin, n);
        atomic_thread_fence(memory_order_seq_cst);
        i->time_ns = now_ns(); i->width = s->extent.width; i->height = s->extent.height;
        i->stride = stride; i->format = s->format;
        memcpy((char *)frames + HEADER + (n % SLOTS) * (size_t)SLOT_BYTES, pixels, bytes);
        atomic_store(&i->end, n);
        atomic_store(&frames->latest, n);
    }
    pthread_mutex_unlock(&frame_lock);
}

static void *work(void *arg) {
    struct swapchain *s = arg; struct device *d = s->dev;
    pthread_mutex_lock(&s->lock);
    for (;;) {
        struct image *im = NULL;
        for (uint32_t k = 0; k < s->count; k++)
            if (s->images[k].state == PENDING && (!im || s->images[k].order < im->order)) im = &s->images[k];
        if (!im) {
            if (s->stopping) break;
            pthread_cond_wait(&s->changed, &s->lock);
            continue;
        }
        pthread_mutex_unlock(&s->lock);
        VkResult r = d->WaitForFences(d->handle, 1, &im->fence, VK_TRUE, UINT64_MAX);
        if (r == VK_SUCCESS) publish(s, im->map); else LOG("fence wait failed %d", r);
        pthread_mutex_lock(&s->lock);
        im->state = FREE;
        pthread_cond_broadcast(&s->changed);
    }
    pthread_mutex_unlock(&s->lock);
    return NULL;
}

static VkResult allocate(struct device *d, VkMemoryRequirements q, VkMemoryPropertyFlags want, VkMemoryPropertyFlags need, VkDeviceMemory *out) {
    for (int pass = 0; pass < 2; pass++) {
        VkMemoryPropertyFlags f = pass ? need : want;
        for (uint32_t i = 0; i < d->memory.memoryTypeCount; i++)
            if ((q.memoryTypeBits >> i & 1) && (d->memory.memoryTypes[i].propertyFlags & f) == f) {
                VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, q.size, i};
                if (d->AllocateMemory(d->handle, &a, NULL, out) == VK_SUCCESS) return VK_SUCCESS;
            }
    }
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}
static void free_swapchain(struct swapchain *s) {
    struct device *d = s->dev;
    if (s->started) {
        pthread_mutex_lock(&s->lock); s->stopping = 1; pthread_cond_broadcast(&s->changed); pthread_mutex_unlock(&s->lock);
        pthread_join(s->worker, NULL);
    }
    for (uint32_t k = 0; k < s->count; k++) {
        struct image *i = &s->images[k];
        d->DestroyCommandPool(d->handle, i->pool, NULL); d->DestroyFence(d->handle, i->fence, NULL);
        d->DestroyBuffer(d->handle, i->buffer, NULL); d->FreeMemory(d->handle, i->host, NULL);
        d->DestroyImage(d->handle, i->image, NULL); d->FreeMemory(d->handle, i->memory, NULL);
    }
    pthread_mutex_destroy(&s->lock); pthread_cond_destroy(&s->changed);
    free(s);
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateSwapchain(VkDevice dev, const VkSwapchainCreateInfoKHR *c, const VkAllocationCallbacks *a, VkSwapchainKHR *out) {
    struct device *d = find_device(dev);
    if (c->imageArrayLayers != 1 || c->minImageCount > MAX_IMAGES) return VK_ERROR_INITIALIZATION_FAILED;
    struct swapchain *s = calloc(1, sizeof *s);
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->dev = d; s->extent = c->imageExtent; s->format = c->imageFormat; s->count = c->minImageCount < 2 ? 2 : c->minImageCount;
    pthread_mutex_init(&s->lock, NULL);
    pthread_condattr_t at; pthread_condattr_init(&at); pthread_condattr_setclock(&at, CLOCK_MONOTONIC);
    pthread_cond_init(&s->changed, &at); pthread_condattr_destroy(&at);
    VkImageFormatListCreateInfo list = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, c->imageFormat,
        {c->imageExtent.width, c->imageExtent.height, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        c->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, c->imageSharingMode, c->queueFamilyIndexCount, c->pQueueFamilyIndices, VK_IMAGE_LAYOUT_UNDEFINED};
    if (c->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) {
        ic.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        for (const VkBaseInStructure *p = c->pNext; p; p = p->pNext)
            if (p->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) { list = *(const VkImageFormatListCreateInfo *)p; list.pNext = NULL; ic.pNext = &list; }
    }
    VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)c->imageExtent.width * c->imageExtent.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkFenceCreateInfo fc = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkResult r = VK_SUCCESS;
    for (uint32_t k = 0; k < s->count && r == VK_SUCCESS; k++) {
        struct image *i = &s->images[k]; VkMemoryRequirements q;
        if ((r = d->CreateImage(dev, &ic, NULL, &i->image))) break;
        d->GetImageMemoryRequirements(dev, i->image, &q);
        if ((r = allocate(d, q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &i->memory))) break;
        if ((r = d->BindImageMemory(dev, i->image, i->memory, 0))) break;
        if ((r = d->CreateBuffer(dev, &bc, NULL, &i->buffer))) break;
        d->GetBufferMemoryRequirements(dev, i->buffer, &q);
        if ((r = allocate(d, q, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host, &i->host))) break;
        if ((r = d->BindBufferMemory(dev, i->buffer, i->host, 0))) break;
        if ((r = d->MapMemory(dev, i->host, 0, VK_WHOLE_SIZE, 0, &i->map))) break;
        r = d->CreateFence(dev, &fc, NULL, &i->fence);
        i->family = UINT32_MAX;
    }
    if (r == VK_SUCCESS && pthread_create(&s->worker, NULL, work, s)) r = VK_ERROR_OUT_OF_HOST_MEMORY;
    else if (r == VK_SUCCESS) s->started = 1;
    LOG("swapchain %ux%u format=%d images=%u result=%d", s->extent.width, s->extent.height, s->format, s->count, r);
    if (r != VK_SUCCESS) { free_swapchain(s); return r; }
    *out = (VkSwapchainKHR)(uintptr_t)s;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL DestroySwapchain(VkDevice dev, VkSwapchainKHR h, const VkAllocationCallbacks *a) {
    if (h) free_swapchain((struct swapchain *)(uintptr_t)h);
}
static VKAPI_ATTR VkResult VKAPI_CALL GetSwapchainImages(VkDevice dev, VkSwapchainKHR h, uint32_t *n, VkImage *out) {
    struct swapchain *s = (void *)(uintptr_t)h;
    if (!out) { *n = s->count; return VK_SUCCESS; }
    uint32_t m = *n < s->count ? *n : s->count;
    for (uint32_t k = 0; k < m; k++) out[k] = s->images[k].image;
    *n = m;
    return m < s->count ? VK_INCOMPLETE : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL AcquireNextImage(VkDevice dev, VkSwapchainKHR h, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t *index) {
    struct swapchain *s = (void *)(uintptr_t)h; struct device *d = s->dev;
    uint64_t end = now_ns(); end = timeout > UINT64_MAX / 4 ? UINT64_MAX / 4 : end + timeout;
    struct timespec ts = {end / 1000000000ull, end % 1000000000ull};
    pthread_mutex_lock(&s->lock);
    uint32_t pick;
    for (;;) {
        for (pick = 0; pick < s->count && s->images[(s->cursor + pick) % s->count].state != FREE; pick++) {}
        if (pick < s->count) break;
        if (!timeout) { pthread_mutex_unlock(&s->lock); return VK_NOT_READY; }
        if (pthread_cond_timedwait(&s->changed, &s->lock, &ts)) { pthread_mutex_unlock(&s->lock); return VK_TIMEOUT; }
    }
    pick = (s->cursor + pick) % s->count;
    s->cursor = (pick + 1) % s->count;
    s->images[pick].state = ACQUIRED;
    pthread_mutex_unlock(&s->lock);
    *index = pick;
    // 用 layer 自己的队列发信号，避免与程序的队列提交竞争。
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 0, NULL, sem ? 1 : 0, &sem};
    pthread_mutex_lock(&d->signal_lock);
    VkResult r = d->QueueSubmit(d->signal_queue, 1, &si, fence);
    pthread_mutex_unlock(&d->signal_lock);
    if (r != VK_SUCCESS) {
        pthread_mutex_lock(&s->lock); s->images[pick].state = FREE; pthread_mutex_unlock(&s->lock);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL AcquireNextImage2(VkDevice dev, const VkAcquireNextImageInfoKHR *i, uint32_t *index) {
    return AcquireNextImage(dev, i->swapchain, i->timeout, i->semaphore, i->fence, index);
}
static void barrier(struct device *d, VkCommandBuffer c, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src, VkAccessFlags dst, VkPipelineStageFlags after, VkPipelineStageFlags before) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, src, dst, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    d->CmdPipelineBarrier(c, after, before, 0, 0, NULL, 0, NULL, 1, &b);
}
// 命令缓冲按图像和队列族录制一次，以后重复提交。
static VkResult record(struct swapchain *s, struct image *i, uint32_t family) {
    struct device *d = s->dev; VkResult r;
    if (i->family == family) return VK_SUCCESS;
    d->DestroyCommandPool(d->handle, i->pool, NULL);
    i->pool = VK_NULL_HANDLE; i->family = UINT32_MAX;
    VkCommandPoolCreateInfo pc = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, family};
    if ((r = d->CreateCommandPool(d->handle, &pc, NULL, &i->pool))) return r;
    VkCommandBufferAllocateInfo ac = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, i->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if ((r = d->AllocateCommandBuffers(d->handle, &ac, &i->cmd))) return r;
    if ((r = d->loader_data(d->handle, i->cmd))) return r;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if ((r = d->BeginCommandBuffer(i->cmd, &bi))) return r;
    barrier(d, i->cmd, i->image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {s->extent.width, s->extent.height, 1}};
    d->CmdCopyImageToBuffer(i->cmd, i->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, i->buffer, 1, &copy);
    barrier(d, i->cmd, i->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_READ_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    VkBufferMemoryBarrier hb = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, i->buffer, 0, VK_WHOLE_SIZE};
    d->CmdPipelineBarrier(i->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1, &hb, 0, NULL);
    if ((r = d->EndCommandBuffer(i->cmd))) return r;
    i->family = family;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL QueuePresent(VkQueue queue, const VkPresentInfoKHR *p) {
    struct device *d = find_device(queue); VkResult worst = VK_SUCCESS;
    uint32_t family = UINT32_MAX;
    for (unsigned q = 0; q < d->queue_count; q++) if (d->queues[q].queue == queue) family = d->queues[q].family;
    VkPipelineStageFlags *stages = alloca(sizeof *stages * (p->waitSemaphoreCount + 1));
    for (uint32_t k = 0; k < p->waitSemaphoreCount; k++) stages[k] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    for (uint32_t n = 0; n < p->swapchainCount; n++) {
        struct swapchain *s = (void *)(uintptr_t)p->pSwapchains[n]; struct image *i = &s->images[p->pImageIndices[n]];
        VkResult r = family == UINT32_MAX ? VK_ERROR_DEVICE_LOST : record(s, i, family);
        if (r == VK_SUCCESS) r = d->ResetFences(d->handle, 1, &i->fence);
        if (r == VK_SUCCESS) {
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, n ? 0 : p->waitSemaphoreCount, p->pWaitSemaphores, stages, 1, &i->cmd, 0, NULL};
            r = d->QueueSubmit(queue, 1, &si, i->fence);
        }
        pthread_mutex_lock(&s->lock);
        if (r == VK_SUCCESS) { i->order = ++s->presents; i->state = PENDING; } else { i->state = FREE; LOG("present failed %d", r); }
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->lock);
        if (p->pResults) p->pResults[n] = r;
        if (r != VK_SUCCESS) worst = r;
    }
    return worst;
}

static VKAPI_ATTR void VKAPI_CALL GetDeviceQueue(VkDevice dev, uint32_t family, uint32_t index, VkQueue *out) {
    struct device *d = find_device(dev);
    d->GetDeviceQueue(dev, family, index, out);
    pthread_mutex_lock(&registry);
    unsigned k = 0;
    while (k < d->queue_count && d->queues[k].queue != *out) k++;
    if (k == d->queue_count && k < 64) { d->queues[k].queue = *out; d->queues[k].family = family; d->queue_count++; }
    pthread_mutex_unlock(&registry);
}
static VKAPI_ATTR void VKAPI_CALL GetDeviceQueue2(VkDevice dev, const VkDeviceQueueInfo2 *i, VkQueue *out) {
    GetDeviceQueue(dev, i->queueFamilyIndex, i->queueIndex, out);
}

static VKAPI_ATTR VkResult VKAPI_CALL SurfaceSupport(VkPhysicalDevice p, uint32_t family, VkSurfaceKHR s, VkBool32 *out) {
    struct instance *i = find_instance(p); VkQueueFamilyProperties f[32]; uint32_t n = 32;
    i->QueueFamilies(p, &n, f);
    *out = family < n && (f[family].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL SurfaceCaps(VkPhysicalDevice p, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR *c) {
    *c = (VkSurfaceCapabilitiesKHR){2, MAX_IMAGES, {UINT32_MAX, UINT32_MAX}, {1, 1}, {2560, 1440}, 1,
        VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL SurfaceCaps2(VkPhysicalDevice p, const VkPhysicalDeviceSurfaceInfo2KHR *i, VkSurfaceCapabilities2KHR *c) {
    return SurfaceCaps(p, i->surface, &c->surfaceCapabilities);
}
static const VkSurfaceFormatKHR formats[] = {
    {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}};
#define LIST(n, out, total, put) do { \
    if (!(out)) { *(n) = (total); return VK_SUCCESS; } \
    uint32_t m = *(n) < (total) ? *(n) : (total); \
    for (uint32_t k = 0; k < m; k++) { put; } \
    *(n) = m; return m < (total) ? VK_INCOMPLETE : VK_SUCCESS; } while (0)
static VKAPI_ATTR VkResult VKAPI_CALL SurfaceFormats(VkPhysicalDevice p, VkSurfaceKHR s, uint32_t *n, VkSurfaceFormatKHR *out) { LIST(n, out, 4u, out[k] = formats[k]); }
static VKAPI_ATTR VkResult VKAPI_CALL SurfaceFormats2(VkPhysicalDevice p, const VkPhysicalDeviceSurfaceInfo2KHR *i, uint32_t *n, VkSurfaceFormat2KHR *out) { LIST(n, out, 4u, out[k].surfaceFormat = formats[k]); }
static const VkPresentModeKHR modes[] = {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
static VKAPI_ATTR VkResult VKAPI_CALL PresentModes(VkPhysicalDevice p, VkSurfaceKHR s, uint32_t *n, VkPresentModeKHR *out) { LIST(n, out, 3u, out[k] = modes[k]); }

// 这些扩展会把假的 swapchain 句柄直接交给驱动，因此对程序隐藏。
static int hidden(const char *name) {
    static const char *const names[] = {"VK_NV_low_latency2", "VK_KHR_present_id", "VK_KHR_present_wait", "VK_EXT_swapchain_maintenance1",
        "VK_EXT_hdr_metadata", "VK_EXT_full_screen_exclusive", "VK_KHR_shared_presentable_image", "VK_GOOGLE_display_timing", "VK_EXT_display_control"};
    for (unsigned k = 0; k < sizeof names / sizeof *names; k++) if (!strcmp(name, names[k])) return 1;
    return 0;
}
static VKAPI_ATTR VkResult VKAPI_CALL DeviceExtensions(VkPhysicalDevice p, const char *layer, uint32_t *n, VkExtensionProperties *out) {
    struct instance *i = find_instance(p);
    if (layer && !strcmp(layer, "VK_LAYER_R5C_offscreen")) { *n = 0; return VK_SUCCESS; }
    uint32_t total = 0;
    VkResult r = i->DeviceExtensions(p, layer, &total, NULL);
    if (r != VK_SUCCESS) return r;
    VkExtensionProperties *all = malloc(sizeof *all * (total + 1));
    if (!all) return VK_ERROR_OUT_OF_HOST_MEMORY;
    r = i->DeviceExtensions(p, layer, &total, all);
    uint32_t kept = 0, room = *n;
    for (uint32_t k = 0; k < total; k++)
        if (!hidden(all[k].extensionName)) { if (out && kept < room) out[kept] = all[k]; kept++; }
    free(all);
    *n = out && room < kept ? room : kept;
    return out && room < kept ? VK_INCOMPLETE : r;
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo *c, const VkAllocationCallbacks *a, VkInstance *out) {
    VkLayerInstanceCreateInfo *l = (void *)c->pNext;
    while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO)) l = (void *)l->pNext;
    if (!l) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = l->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    l->u.pLayerInfo = l->u.pLayerInfo->pNext;
    VkResult r = ((PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance"))(c, a, out);
    if (r != VK_SUCCESS) return r;
    struct instance *i = calloc(1, sizeof *i);
    i->key = KEY(*out); i->handle = *out; i->gipa = gipa;
    i->DestroyInstance = (void *)gipa(*out, "vkDestroyInstance");
    i->MemoryProperties = (void *)gipa(*out, "vkGetPhysicalDeviceMemoryProperties");
    i->QueueFamilies = (void *)gipa(*out, "vkGetPhysicalDeviceQueueFamilyProperties");
    i->DeviceExtensions = (void *)gipa(*out, "vkEnumerateDeviceExtensionProperties");
    pthread_mutex_lock(&registry); i->next = instances; instances = i; pthread_mutex_unlock(&registry);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance h, const VkAllocationCallbacks *a) {
    if (!h) return;
    struct instance *i = find_instance(h);
    pthread_mutex_lock(&registry);
    for (struct instance **p = &instances; *p; p = &(*p)->next) if (*p == i) { *p = i->next; break; }
    pthread_mutex_unlock(&registry);
    i->DestroyInstance(h, a);
    free(i);
}
static VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice p, const VkDeviceCreateInfo *c, const VkAllocationCallbacks *a, VkDevice *out) {
    struct instance *i = find_instance(p);
    VkLayerDeviceCreateInfo *l = (void *)c->pNext, *cb = l;
    while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO)) l = (void *)l->pNext;
    while (cb && !(cb->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && cb->function == VK_LOADER_DATA_CALLBACK)) cb = (void *)cb->pNext;
    if (!l || !cb) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = l->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = l->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    l->u.pLayerInfo = l->u.pLayerInfo->pNext;
    // 多申请一条队列，专门给 acquire 的信号量和 fence 发信号。
    VkQueueFamilyProperties f[32]; uint32_t families = 32, family = 0, index = 0;
    i->QueueFamilies(p, &families, f);
    uint32_t n = c->queueCreateInfoCount; int found = 0;
    VkDeviceQueueCreateInfo *q = calloc(n + 1, sizeof *q); float *prio = NULL; static const float one = 1.0f;
    memcpy(q, c->pQueueCreateInfos, n * sizeof *q);
    for (uint32_t k = 0; k < n && !found; k++)
        if (!q[k].flags && q[k].queueFamilyIndex < families && q[k].queueCount < f[q[k].queueFamilyIndex].queueCount) {
            prio = malloc(sizeof *prio * (q[k].queueCount + 1));
            memcpy(prio, q[k].pQueuePriorities, sizeof *prio * q[k].queueCount);
            prio[q[k].queueCount] = 1.0f;
            family = q[k].queueFamilyIndex; index = q[k].queueCount++; q[k].pQueuePriorities = prio; found = 1;
        }
    for (uint32_t m = 0; m < families && !found; m++) {
        int used = 0;
        for (uint32_t k = 0; k < n; k++) used |= q[k].queueFamilyIndex == m;
        if (!used && f[m].queueCount) { q[n++] = (VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, m, 1, &one}; family = m; index = 0; found = 1; }
    }
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (found) {
        VkDeviceCreateInfo dc = *c; dc.queueCreateInfoCount = n; dc.pQueueCreateInfos = q;
        r = ((PFN_vkCreateDevice)gipa(i->handle, "vkCreateDevice"))(p, &dc, a, out);
    } else LOG("no spare queue");
    free(q); free(prio);
    if (r != VK_SUCCESS) return r;
    struct device *d = calloc(1, sizeof *d);
    d->key = KEY(*out); d->handle = *out; d->gdpa = gdpa; d->loader_data = cb->u.pfnSetDeviceLoaderData;
#define X(name) d->name = (void *)gdpa(*out, "vk" #name);
    DEVICE_FUNCS(X)
#undef X
    i->MemoryProperties(p, &d->memory);
    pthread_mutex_init(&d->signal_lock, NULL);
    d->GetDeviceQueue(*out, family, index, &d->signal_queue);
    d->loader_data(*out, d->signal_queue);
    pthread_mutex_lock(&registry); d->next = devices; devices = d; pthread_mutex_unlock(&registry);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice h, const VkAllocationCallbacks *a) {
    if (!h) return;
    struct device *d = find_device(h);
    pthread_mutex_lock(&registry);
    if (devices == d) devices = d->next;
    else for (struct device *p = devices; p; p = p->next) if (p->next == d) { p->next = d->next; break; }
    pthread_mutex_unlock(&registry);
    d->DestroyDevice(h, a);
    free(d);
}

// ---- 缓冲区和映射跟踪：把 GPU 地址换成 VkBuffer，并取得参数缓冲的 CPU 指针
struct mem { VkDeviceMemory handle; char *map; uint32_t type; };
struct buf { VkBuffer handle; VkDeviceMemory memory; VkDeviceSize offset, size; VkDeviceAddress address; VkBufferUsageFlags usage; };
#define TABLE 65536
static struct mem mems[TABLE]; static struct buf bufs[TABLE];
// 读多写少：每个线程只锁自己那一片，写入时锁全部。共用一把锁时录制线程会互相拖慢。
#define SHARDS 16
static struct { _Alignas(64) pthread_rwlock_t lock; } track[SHARDS] = {[0 ... SHARDS - 1] = {PTHREAD_RWLOCK_INITIALIZER}};
static unsigned shard(void) {
    static _Atomic unsigned threads; static __thread unsigned mine; // 0 表示尚未分配
    if (!mine) mine = 1 + atomic_fetch_add(&threads, 1) % SHARDS;
    return mine - 1;
}
static void track_read(void) { pthread_rwlock_rdlock(&track[shard()].lock); }
static void track_read_end(void) { pthread_rwlock_unlock(&track[shard()].lock); }
static void track_write(void) { for (unsigned k = 0; k < SHARDS; k++) pthread_rwlock_wrlock(&track[k].lock); }
static void track_write_end(void) { for (unsigned k = SHARDS; k--;) pthread_rwlock_unlock(&track[k].lock); }
static unsigned slot_of(uint64_t h) { return (unsigned)((h * 0x9E3779B97F4A7C15ull) >> 48); }
// 开放寻址表。删除的位置标记为 GONE，插入时复用，长时间运行也不会填满。
#define GONE ((void *)1)
#define FIND(table, h, add) ({ unsigned k = slot_of((uint64_t)(h)), n = 0, spot = TABLE; \
    for (; n < TABLE && table[k].handle && table[k].handle != (h); n++, k = (k + 1) % TABLE) if (spot == TABLE && (void *)table[k].handle == GONE) spot = k; \
    int hit = n < TABLE && table[k].handle == (h); \
    if (!hit && spot == TABLE && n < TABLE) spot = k; \
    hit ? &table[k] : (add) && spot < TABLE ? &table[spot] : NULL; })
// 索引缓冲按地址排序，录制时二分查找。逐项扫描整张表会占掉大半 CPU。
struct span { VkDeviceAddress from, to; VkBuffer handle; };
static struct span *spans; static unsigned span_count, span_room; // 由 track 保护
static unsigned span_at(VkDeviceAddress x) { // 起点不大于 x 的段数
    unsigned lo = 0, hi = span_count;
    while (lo < hi) { unsigned mid = (lo + hi) / 2; if (spans[mid].from <= x) lo = mid + 1; else hi = mid; }
    return lo;
}
static void span_remove(VkBuffer h, VkDeviceAddress from) { // 需持有写锁
    for (unsigned k = span_at(from); k-- && spans[k].from == from;)
        if (spans[k].handle == h) { memmove(spans + k, spans + k + 1, (--span_count - k) * sizeof *spans); return; }
}
static void span_add(struct buf *b) { // 需持有写锁
    if (span_count == span_room) {
        unsigned room = span_room ? span_room * 2 : 1024; struct span *more = realloc(spans, room * sizeof *more);
        if (!more) return;
        spans = more; span_room = room;
    }
    unsigned k = span_at(b->address);
    memmove(spans + k + 1, spans + k, (span_count++ - k) * sizeof *spans);
    spans[k] = (struct span){b->address, b->address + b->size, b->handle};
}
static VKAPI_ATTR VkResult VKAPI_CALL TAllocateMemory(VkDevice dev, const VkMemoryAllocateInfo *i, const VkAllocationCallbacks *a, VkDeviceMemory *out) {
    // CPU 可直写的显存（BAR）全卡只有 256 MB，几个客户端就占满。之后 DXVK 每帧重试上千次，每次失败都要抢驱动的全局锁，
    // 帧率掉到个位数。刚失败过的类型，1 秒内同样大或更大的申请直接报失败，让它退回普通内存。
    static _Atomic uint64_t failed_at[VK_MAX_MEMORY_TYPES], failed_size[VK_MAX_MEMORY_TYPES];
    unsigned type = i->memoryTypeIndex % VK_MAX_MEMORY_TYPES;
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
    uint64_t now = (uint64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000, last = atomic_load(&failed_at[type]);
    if (last && now - last < 1000 && i->allocationSize >= atomic_load(&failed_size[type])) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    VkResult r = find_device(dev)->AllocateMemory(dev, i, a, out);
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY) { atomic_store(&failed_size[type], i->allocationSize); atomic_store(&failed_at[type], now); }
    if (r == VK_SUCCESS) { track_write(); struct mem *m = FIND(mems, *out, 1); if (m) *m = (struct mem){*out, NULL, i->memoryTypeIndex}; track_write_end(); }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL TMapMemory(VkDevice dev, VkDeviceMemory h, VkDeviceSize off, VkDeviceSize size, VkMemoryMapFlags f, void **p) {
    VkResult r = find_device(dev)->MapMemory(dev, h, off, size, f, p);
    if (r == VK_SUCCESS) { track_write(); struct mem *m = FIND(mems, h, 0); if (m) m->map = (char *)*p - off; track_write_end(); }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL TCreateBuffer(VkDevice dev, const VkBufferCreateInfo *c, const VkAllocationCallbacks *a, VkBuffer *out) {
    VkResult r = find_device(dev)->CreateBuffer(dev, c, a, out);
    if (r == VK_SUCCESS) { track_write(); struct buf *b = FIND(bufs, *out, 1); if (b) *b = (struct buf){*out, 0, 0, c->size, 0, c->usage}; track_write_end(); }
    return r;
}
static void bound(VkBuffer h, VkDeviceMemory m, VkDeviceSize off) {
    track_write(); struct buf *b = FIND(bufs, h, 0); if (b) { b->memory = m; b->offset = off; } track_write_end();
}
static VKAPI_ATTR VkResult VKAPI_CALL TBindBufferMemory(VkDevice dev, VkBuffer h, VkDeviceMemory m, VkDeviceSize off) { bound(h, m, off); return find_device(dev)->BindBufferMemory(dev, h, m, off); }
static VKAPI_ATTR VkResult VKAPI_CALL TBindBufferMemory2(VkDevice dev, uint32_t n, const VkBindBufferMemoryInfo *i) {
    for (uint32_t k = 0; k < n; k++) bound(i[k].buffer, i[k].memory, i[k].memoryOffset);
    return find_device(dev)->BindBufferMemory2(dev, n, i);
}
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL TGetAddress(VkDevice dev, const VkBufferDeviceAddressInfo *i) {
    VkDeviceAddress x = find_device(dev)->GetBufferDeviceAddress(dev, i);
    track_write(); struct buf *b = FIND(bufs, i->buffer, 0);
    if (b && b->address != x && (b->usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) {
        if (b->address) span_remove(b->handle, b->address);
        b->address = x; span_add(b);
    }
    track_write_end();
    return x;
}
static VKAPI_ATTR void VKAPI_CALL TFreeMemory(VkDevice dev, VkDeviceMemory h, const VkAllocationCallbacks *a) {
    if (h) { track_write(); struct mem *m = FIND(mems, h, 0); if (m) *m = (struct mem){.handle = (VkDeviceMemory)GONE}; track_write_end(); }
    find_device(dev)->FreeMemory(dev, h, a);
}
static VKAPI_ATTR void VKAPI_CALL TDestroyBuffer(VkDevice dev, VkBuffer h, const VkAllocationCallbacks *a) {
    if (h) { track_write(); struct buf *b = FIND(bufs, h, 0); if (b) { if (b->address) span_remove(h, b->address); *b = (struct buf){.handle = (VkBuffer)GONE}; } track_write_end(); }
    find_device(dev)->DestroyBuffer(dev, h, a);
}
static int by_address(VkDeviceAddress x, uint32_t size, struct span *out) { // 需持有读锁
    for (unsigned k = span_at(x); k--;) if (x + size <= spans[k].to) { *out = spans[k]; return 1; }
    return 0;
}

// ---- 展开 DGC
// 游戏用 ExecuteIndirect{索引缓冲视图, DrawIndexed} 画世界几何，vkd3d 转成 VK_NV_device_generated_commands，
// NVIDIA 535 执行它会挂起（Xid 109，DEVICE_LOST）。参数由 CPU 写在已映射内存里，录制时直接读出并改成普通绘制。
struct layout { VkIndirectCommandsLayoutNV handle; int simple; uint32_t draw_offset, index_offset, stride; VkIndexType types[4]; uint32_t values[4], type_count; };
static struct layout layouts[256];
static VKAPI_ATTR VkResult VKAPI_CALL CreateLayout(VkDevice dev, const VkIndirectCommandsLayoutCreateInfoNV *c, const VkAllocationCallbacks *a, VkIndirectCommandsLayoutNV *out) {
    VkResult r = find_device(dev)->CreateIndirectCommandsLayoutNV(dev, c, a, out);
    if (r != VK_SUCCESS) return r;
    struct layout l = {.handle = *out, .stride = c->pStreamStrides[0]};
    const VkIndirectCommandsLayoutTokenNV *t = c->pTokens;
    l.simple = c->pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && c->streamCount == 1 && c->tokenCount == 2
        && t[0].tokenType == VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_NV && t[1].tokenType == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_NV && t[0].indexTypeCount <= 4;
    if (l.simple) {
        l.index_offset = t[0].offset; l.draw_offset = t[1].offset; l.type_count = t[0].indexTypeCount;
        for (uint32_t k = 0; k < l.type_count; k++) { l.types[k] = t[0].pIndexTypes[k]; l.values[k] = t[0].pIndexTypeValues[k]; }
    }
    track_write();
    unsigned k = 0; while (k < 256 && layouts[k].handle && layouts[k].handle != *out) k++;
    if (k < 256) layouts[k] = l;
    track_write_end();
    LOG("indirect layout: %s", l.simple && k < 256 ? "expanded to plain draws" : "left to the driver");
    return r;
}
static VKAPI_ATTR void VKAPI_CALL DestroyLayout(VkDevice dev, VkIndirectCommandsLayoutNV h, const VkAllocationCallbacks *a) {
    track_write();
    for (unsigned k = 0; k < 256; k++) if (h && layouts[k].handle == h) layouts[k] = (struct layout){0};
    track_write_end();
    find_device(dev)->DestroyIndirectCommandsLayoutNV(dev, h, a);
}
// 索引缓冲绑定和绘制状态对调用者而言在 DGC 之后本就是未定义的，vkd3d 会重新设置。
static VKAPI_ATTR void VKAPI_CALL ExecuteGenerated(VkCommandBuffer cmd, VkBool32 pre, const VkGeneratedCommandsInfoNV *g) {
    struct device *d = find_device(cmd);
    track_read();
    struct layout *l = NULL;
    for (unsigned k = 0; k < 256 && !l; k++) if (layouts[k].handle == g->indirectCommandsLayout) l = &layouts[k];
    struct buf *b = l && l->simple && !g->sequencesCountBuffer && !g->sequencesIndexBuffer ? FIND(bufs, g->pStreams[0].buffer, 0) : NULL;
    struct mem *m = b && b->memory ? FIND(mems, b->memory, 0) : NULL;
    if (!m || !m->map) {
        static _Atomic int warned;
        track_read_end();
        if (!atomic_exchange(&warned, 1)) LOG("indirect draw left to the driver");
        d->CmdExecuteGeneratedCommandsNV(cmd, pre, g);
        return;
    }
    const char *p = m->map + b->offset + g->pStreams[0].offset;
    for (uint32_t i = 0; i < g->sequencesCount; i++, p += l->stride) {
        VkBindIndexBufferIndirectCommandNV x; VkDrawIndexedIndirectCommand draw; struct span ib; uint32_t t = 0;
        memcpy(&x, p + l->index_offset, sizeof x); memcpy(&draw, p + l->draw_offset, sizeof draw);
        while (t < l->type_count && l->values[t] != x.indexType) t++;
        if (!draw.indexCount || !draw.instanceCount || t == l->type_count) continue;
        if (!by_address(x.bufferAddress, x.size, &ib)) {
            static _Atomic unsigned lost;
            unsigned n = atomic_fetch_add(&lost, 1); if (n < 5) LOG("index buffer %lx not found", x.bufferAddress);
            continue;
        }
        d->CmdBindIndexBuffer(cmd, ib.handle, x.bufferAddress - ib.from, l->types[t]);
        d->CmdDrawIndexed(cmd, draw.indexCount, draw.instanceCount, draw.firstIndex, draw.vertexOffset, draw.firstInstance);
    }
    track_read_end();
}

// 多线程编译着色器时驱动会短暂返回显存不足（BAR1 只有 256 MiB），vkd3d 不重试，游戏随即空指针崩溃。
#define RETRY(kind) \
static VKAPI_ATTR VkResult VKAPI_CALL Create##kind##Pipelines(VkDevice dev, VkPipelineCache cache, uint32_t n, const Vk##kind##PipelineCreateInfo *c, const VkAllocationCallbacks *a, VkPipeline *out) { \
    struct device *d = find_device(dev); VkResult r; \
    for (int tries = 0;; tries++) { \
        r = d->Create##kind##Pipelines(dev, cache, n, c, a, out); \
        if ((r != VK_ERROR_OUT_OF_DEVICE_MEMORY && r != VK_ERROR_OUT_OF_HOST_MEMORY) || tries == 100) { if (tries) LOG("pipeline retry %d times, result %d", tries, r); return r; } \
        for (uint32_t k = 0; k < n; k++) if (out[k]) { d->DestroyPipeline(dev, out[k], a); out[k] = VK_NULL_HANDLE; } \
        usleep(50000); \
    } \
}
RETRY(Graphics)
RETRY(Compute)

struct entry { const char *name; PFN_vkVoidFunction f; };
#define E(name, f) {"vk" name, (PFN_vkVoidFunction)f}
static const struct entry physical[] = {
    E("CreateDevice", CreateDevice), E("EnumerateDeviceExtensionProperties", DeviceExtensions),
    E("GetPhysicalDeviceSurfaceSupportKHR", SurfaceSupport), E("GetPhysicalDeviceSurfaceCapabilitiesKHR", SurfaceCaps),
    E("GetPhysicalDeviceSurfaceCapabilities2KHR", SurfaceCaps2), E("GetPhysicalDeviceSurfaceFormatsKHR", SurfaceFormats),
    E("GetPhysicalDeviceSurfaceFormats2KHR", SurfaceFormats2), E("GetPhysicalDeviceSurfacePresentModesKHR", PresentModes), {0}};
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL gdpa_(VkDevice, const char *);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL gipa_(VkInstance, const char *);
static const struct entry device_level[] = {
    E("GetDeviceProcAddr", gdpa_), E("DestroyDevice", DestroyDevice), E("GetDeviceQueue", GetDeviceQueue), E("GetDeviceQueue2", GetDeviceQueue2),
    E("CreateSwapchainKHR", CreateSwapchain), E("DestroySwapchainKHR", DestroySwapchain), E("GetSwapchainImagesKHR", GetSwapchainImages),
    E("AcquireNextImageKHR", AcquireNextImage), E("AcquireNextImage2KHR", AcquireNextImage2), E("QueuePresentKHR", QueuePresent),
    E("AllocateMemory", TAllocateMemory), E("FreeMemory", TFreeMemory), E("MapMemory", TMapMemory), E("CreateBuffer", TCreateBuffer), E("DestroyBuffer", TDestroyBuffer),
    E("BindBufferMemory", TBindBufferMemory), E("BindBufferMemory2", TBindBufferMemory2), E("BindBufferMemory2KHR", TBindBufferMemory2),
    E("GetBufferDeviceAddress", TGetAddress), E("GetBufferDeviceAddressKHR", TGetAddress),
    E("CreateGraphicsPipelines", CreateGraphicsPipelines), E("CreateComputePipelines", CreateComputePipelines),
    E("CreateIndirectCommandsLayoutNV", CreateLayout), E("DestroyIndirectCommandsLayoutNV", DestroyLayout), E("CmdExecuteGeneratedCommandsNV", ExecuteGenerated), {0}};
static const struct entry instance_level[] = {E("GetInstanceProcAddr", gipa_), E("CreateInstance", CreateInstance), E("DestroyInstance", DestroyInstance), {0}};
static PFN_vkVoidFunction lookup(const struct entry *e, const char *name) {
    for (; e->name; e++) if (!strcmp(e->name, name)) return e->f;
    return NULL;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL gdpa_(VkDevice d, const char *name) {
    PFN_vkVoidFunction f = lookup(device_level, name);
    return f ? f : find_device(d)->gdpa(d, name);
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL gipa_(VkInstance i, const char *name) {
    PFN_vkVoidFunction f = lookup(instance_level, name);
    if (!f) f = lookup(physical, name);
    if (!f) f = lookup(device_level, name);
    if (f || !i) return f;
    return find_instance(i)->gipa(i, name);
}
EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v) {
    if (v->loaderLayerInterfaceVersion > 2) v->loaderLayerInterfaceVersion = 2;
    // 不提供 GetPhysicalDeviceProcAddr：loader 1.3.204 把它转发给 NVIDIA 535 时会因实例指针不符而崩溃，
    // Wine 查询较新的函数名就会触发。这里拦截的函数 loader 都认识，用不到该入口。
    v->pfnGetInstanceProcAddr = gipa_; v->pfnGetDeviceProcAddr = gdpa_; v->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
